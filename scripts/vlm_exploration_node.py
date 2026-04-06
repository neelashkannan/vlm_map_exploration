#!/usr/bin/env python3
"""VLM-guided exploration node using Kimi K2.5 multimodal model.

Subscribes to /map (OccupancyGrid), renders it as an annotated image with robot
pose and coordinate axes, sends it to Moonshot AI's Kimi K2.5 for analysis, and
navigates to the AI-suggested exploration point via Nav2 NavigateToPose action.
"""

import base64
import io
import json
import math
import os
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from rclpy.duration import Duration
from rclpy.action import ActionClient

from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

import tf2_ros

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# 8-connected neighbors for BFS flood-fill
NEIGHBORS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# ---------------------------------------------------------------------------
# System prompt for the VLM
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are an exploration planner for a differential-drive mobile robot mapping an \
indoor environment (restaurant). You will receive an annotated occupancy grid map \
image. The map uses the following color coding:

- **White** — free / traversable space
- **Black** — walls and obstacles (occupied)
- **Gray (#808080)** — unknown / unexplored space
- **Red circle with arrow** — the robot's current position and heading
- **Blue dots** — previously visited exploration goals (reached successfully)
- **Orange X marks** — failed/unreachable goals (navigation timed out — AVOID these areas)
- **Green circle** — suggested minimum-distance ring from the robot (if shown)

The image has labeled X and Y axes showing real-world coordinates in meters. \
The map resolution is provided in the text prompt.

Your task: analyze the map and choose the **single best point** the robot should \
navigate to next for maximum exploration coverage.

Critical rules:
1. **Maximize new area per move.** Pick the frontier (gray/white boundary) that \
will reveal the LARGEST unexplored region. Prefer wide-open gray areas over \
narrow slits.
2. **Prefer moderate distance (3-6 meters).** Goals too close waste time with \
tiny coverage gain. Goals too far risk obstacles. The sweet spot is 3-6 m from \
the robot.
3. **Move to a DIFFERENT part of the map than recent goals.** If the user message \
says the robot is stagnating, pick a goal on the OPPOSITE side of the map from \
the robot's current position.
4. **Avoid clusters of blue dots** — those areas are already well-explored.
5. **Stay at least 1.0 m away from any orange X mark** — those goals failed.
6. The point MUST be on free (white) space, right at the boundary with unknown \
(gray) space. Never pick inside walls (black) or deep unknown (gray).
7. If the robot is surrounded by walls with only one exit corridor, pick a point \
along that corridor leading AWAY from the dead end.
8. The goal MUST be reachable from the robot through connected white (free) \
space. Do NOT suggest goals that require crossing walls (black) or large \
unknown (gray) regions. Visually trace a path from the red circle to your \
goal — it should follow white corridors without crossing black or gray.
9. Keep goals at least 0.3m away from walls. Goals in narrow passages or \
tight corners are likely to fail.

Return ONLY valid JSON (no markdown, no extra text):
{"x": <float>, "y": <float>, "reasoning": "<brief explanation>"}
"""

# Stagnation-aware prompt addition
STAGNATION_HINT = (
    "IMPORTANT: The robot has been exploring the same area for too many cycles "
    "without discovering new space. You MUST pick a goal at least {min_dist:.1f}m "
    "away from the robot, ideally on the OPPOSITE side of the map from the "
    "robot's current position. Look for the largest gray (unknown) region that "
    "is far from all blue dots and orange X marks."
)


class VlmExplorationNode(Node):
    """ROS2 node that uses a vision-language model to guide frontier exploration."""

    # Map cell value semantics (from OccupancyGrid)
    _FREE = 0
    _UNKNOWN = -1

    def __init__(self):
        super().__init__("vlm_exploration")

        # ----- Parameters -----
        # use_sim_time is declared by ROS2 infrastructure; don't re-declare it.

        # API
        self.declare_parameter("api_base_url", "https://api.moonshot.ai/v1")
        self.declare_parameter("model_name", "kimi-k2.5")
        self.declare_parameter("api_key_env_var", "MOONSHOT_API_KEY")
        self.declare_parameter("api_key", "")
        self.declare_parameter("max_tokens", 512)

        # Timing
        self.declare_parameter("vlm_query_interval", 2.0)  # min seconds between queries
        self.declare_parameter("navigation_timeout", 90.0)
        self.declare_parameter("step_period", 1.0)
        self.declare_parameter("startup_delay", 15.0)

        # Map rendering
        self.declare_parameter("image_scale", 4)  # pixels per map cell
        self.declare_parameter("save_debug_images", False)
        self.declare_parameter("debug_image_dir", "/tmp/vlm_exploration")

        # Exploration
        self.declare_parameter("completion_threshold", 95.0)  # known %
        self.declare_parameter("min_known_area", 20.0)  # m² — prevent false completion on tiny maps
        self.declare_parameter("max_exploration_time", 900.0)
        self.declare_parameter("max_queries", 100)
        self.declare_parameter("goal_tolerance_xy", 0.35)
        self.declare_parameter("min_goal_distance", 1.5)
        self.declare_parameter("max_goal_distance", 13.0)

        # Goal bounds (restaurant defaults)
        self.declare_parameter("goal_bounds_min_x", -6.8)
        self.declare_parameter("goal_bounds_max_x", 6.8)
        self.declare_parameter("goal_bounds_min_y", -4.2)
        self.declare_parameter("goal_bounds_max_y", 6.2)

        # Frames
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("robot_base_frame", "base_footprint")

        # ----- State -----
        self.state = "waiting_for_map"
        self.map_msg = None
        self.known_pct = 0.0
        self.known_area_m2 = 0.0
        self.visited_goals = []  # list of (x, y) — successfully reached
        self.failed_goals = []  # list of (x, y) — timed out or failed
        self.query_count = 0
        self.last_query_time = 0.0
        self.nav_start_time = None
        self._nav_wall_start = None  # wall-clock navigation start for fallback timeout
        self.current_goal = None  # (x, y)
        self.start_time = None
        self.last_vlm_reasoning = ""
        self._total_vlm_time = 0.0  # cumulative VLM API call duration
        self._last_vlm_duration = 0.0  # last VLM query duration

        # ----- Stagnation detection -----
        self._stagnation_window = 4  # queries to look back
        self._stagnation_threshold = 1.5  # min % coverage gain per window
        self._coverage_history = []  # list of (query_count, known_pct)
        self._is_stagnating = False
        self._consecutive_fails = 0  # consecutive navigation failures
        self._goal_gen = 0  # monotonic counter to ignore stale callbacks
        self._api_backoff = 0.0  # extra delay after API errors (seconds)

        # ----- Goal rejection tracking -----
        self._consecutive_rejects = 0  # consecutive Nav2 goal rejections
        self._nav2_ready = False  # True once Nav2 accepts first goal

        # ----- Position-based stagnation -----
        self._last_position = None   # (x, y) last recorded position
        self._last_moved_time = None  # time when robot last moved > threshold
        self._pos_stagnation_threshold = 0.5  # meters — must move this far
        self._pos_stagnation_timeout = 60.0   # seconds without movement → stuck

        # ----- BFS reachability cache -----
        self._reachable_cache = None

        # ----- TF2 -----
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ----- Subscribers -----
        map_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )
        self.create_subscription(OccupancyGrid, "/map", self._map_cb, map_qos)

        # ----- Publishers -----
        self.status_pub = self.create_publisher(String, "/vlm_exploration/status", 10)
        self.marker_pub = self.create_publisher(
            MarkerArray, "/vlm_exploration/goal_markers", 10
        )

        # Publish markers at 2 Hz so Foxglove always has fresh data
        self.create_timer(0.5, self._publish_markers)

        # ----- Nav2 action client -----
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self._goal_handle = None

        # ----- OpenAI client (deferred init) -----
        self._openai_client = None
        self._api_available = None  # None = unchecked

        # ----- Main loop timer -----
        period = self._p("step_period")
        self.create_timer(period, self._step)

        self.get_logger().info(
            f"VLM exploration node started. Model: {self._p('model_name')}, "
            f"API: {self._p('api_base_url')}"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _p(self, name):
        """Shorthand to get a parameter value."""
        return self.get_parameter(name).value

    def _publish_status(self, text: str):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    def _publish_markers(self):
        """Publish visualization markers for all goals."""
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        frame = self._p("map_frame")
        mid = 0  # marker id counter

        def _sphere(x, y, r, g, b, a, scale, ns, label=""):
            nonlocal mid
            m = Marker()
            m.header.frame_id = frame
            m.header.stamp = stamp
            m.ns = ns
            m.id = mid
            mid += 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = x
            m.pose.position.y = y
            m.pose.position.z = 0.15
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = scale
            m.color = ColorRGBA(r=r, g=g, b=b, a=a)
            m.lifetime.sec = 1  # auto-expire if we stop publishing
            ma.markers.append(m)
            if label:
                t = Marker()
                t.header.frame_id = frame
                t.header.stamp = stamp
                t.ns = ns + "_text"
                t.id = mid
                mid += 1
                t.type = Marker.TEXT_VIEW_FACING
                t.action = Marker.ADD
                t.pose.position.x = x
                t.pose.position.y = y
                t.pose.position.z = 0.5
                t.pose.orientation.w = 1.0
                t.scale.z = 0.18
                t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.9)
                t.text = label
                t.lifetime.sec = 1
                ma.markers.append(t)

        # Visited goals — blue
        for i, (vx, vy) in enumerate(self.visited_goals):
            _sphere(vx, vy, 0.2, 0.4, 1.0, 0.7, 0.15, "visited", f"V{i+1}")

        # Failed goals — red
        for i, (fx, fy) in enumerate(self.failed_goals):
            _sphere(fx, fy, 1.0, 0.2, 0.0, 0.8, 0.18, "failed", f"F{i+1}")

        # Current active goal — bright green, larger
        if self.current_goal and self.state == "navigating":
            gx, gy = self.current_goal
            reason = self.last_vlm_reasoning[:60] if self.last_vlm_reasoning else ""
            _sphere(gx, gy, 0.0, 1.0, 0.0, 0.95, 0.25, "current",
                    f"GOAL #{self.query_count}\n({gx:.1f},{gy:.1f})\n{reason}")

        # Delete-all marker to clear stale markers on each cycle
        clear = Marker()
        clear.header.frame_id = frame
        clear.header.stamp = stamp
        clear.ns = "clear"
        clear.id = 9999
        clear.action = Marker.DELETEALL
        ma.markers.insert(0, clear)

        self.marker_pub.publish(ma)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    # ------------------------------------------------------------------
    # Map callback
    # ------------------------------------------------------------------
    def _map_cb(self, msg: OccupancyGrid):
        self.map_msg = msg
        self._reachable_cache = None  # invalidate BFS cache on map update
        total = len(msg.data)
        if total == 0:
            return
        known = sum(1 for c in msg.data if c >= 0)
        self.known_pct = 100.0 * known / total
        res = msg.info.resolution
        self.known_area_m2 = known * res * res

    # ------------------------------------------------------------------
    # Robot pose via TF2
    # ------------------------------------------------------------------
    def _current_robot_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(
                self._p("map_frame"),
                self._p("robot_base_frame"),
                rclpy.time.Time(),
                timeout=Duration(seconds=0.3),
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ):
            return None
        q = t.transform.rotation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny, cosy)
        return (t.transform.translation.x, t.transform.translation.y, yaw)

    # ------------------------------------------------------------------
    # Map rendering
    # ------------------------------------------------------------------
    def _render_map_image(self, robot_pose) -> bytes:
        """Render OccupancyGrid as annotated PNG, return bytes."""
        msg = self.map_msg
        w, h = msg.info.width, msg.info.height
        res = msg.info.resolution
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y
        scale = self._p("image_scale")

        # Build RGB array
        data = np.array(msg.data, dtype=np.int8).reshape((h, w))
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[data == 0] = [255, 255, 255]     # free → white
        rgb[data == -1] = [180, 180, 180]     # unknown → gray
        occupied = data > 0
        rgb[occupied] = [0, 0, 0]             # occupied → black

        # Flip vertically (OccupancyGrid row 0 = bottom of map)
        rgb = np.flipud(rgb)

        # Scale up
        img = Image.fromarray(rgb, "RGB")
        img = img.resize((w * scale, h * scale), Image.NEAREST)
        draw = ImageDraw.Draw(img)

        def world_to_px(wx, wy):
            """Convert world coords to pixel coords in the scaled image."""
            mx = (wx - ox) / res
            my = (wy - oy) / res
            px = int(mx * scale)
            py = int((h - 1 - my) * scale)
            return px, py

        # Draw coordinate axes / tick marks along edges
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(10, scale * 2))
        except (OSError, IOError):
            font = ImageFont.load_default()

        # X-axis ticks (bottom)
        x_min_world = ox
        x_max_world = ox + w * res
        y_min_world = oy
        y_max_world = oy + h * res

        tick_step = max(1.0, round((x_max_world - x_min_world) / 10))
        x_tick = math.ceil(x_min_world / tick_step) * tick_step
        while x_tick < x_max_world:
            px, _ = world_to_px(x_tick, y_min_world)
            py_bottom = h * scale - 1
            draw.line([(px, py_bottom - 6 * scale // 4), (px, py_bottom)], fill=(0, 0, 200), width=1)
            draw.text((px + 2, py_bottom - 5 * scale // 2), f"{x_tick:.0f}", fill=(0, 0, 200), font=font)
            x_tick += tick_step

        # Y-axis ticks (left)
        y_tick = math.ceil(y_min_world / tick_step) * tick_step
        while y_tick < y_max_world:
            _, py = world_to_px(x_min_world, y_tick)
            draw.line([(0, py), (6 * scale // 4, py)], fill=(0, 0, 200), width=1)
            draw.text((2, py - 4 * scale // 2), f"{y_tick:.0f}", fill=(0, 0, 200), font=font)
            y_tick += tick_step

        # Draw axis labels
        draw.text((w * scale // 2, h * scale - 3 * scale), "X (m)", fill=(0, 0, 200), font=font)
        draw.text((2, 2), "Y (m)", fill=(0, 0, 200), font=font)

        # Draw visited goals (blue dots)
        for gx, gy in self.visited_goals:
            gpx, gpy = world_to_px(gx, gy)
            r = max(3, scale)
            draw.ellipse([gpx - r, gpy - r, gpx + r, gpy + r], fill=(0, 100, 255))

        # Draw failed goals (orange X marks)
        for gx, gy in self.failed_goals:
            gpx, gpy = world_to_px(gx, gy)
            r = max(4, scale + 1)
            draw.line([(gpx - r, gpy - r), (gpx + r, gpy + r)], fill=(255, 140, 0), width=max(2, scale // 2))
            draw.line([(gpx + r, gpy - r), (gpx - r, gpy + r)], fill=(255, 140, 0), width=max(2, scale // 2))

        # Draw robot pose (red circle + heading arrow)
        if robot_pose:
            rx, ry, ryaw = robot_pose
            rpx, rpy = world_to_px(rx, ry)
            rr = max(5, scale * 2)
            draw.ellipse([rpx - rr, rpy - rr, rpx + rr, rpy + rr], fill=(255, 0, 0))
            # Arrow for heading
            arrow_len = max(10, scale * 4)
            ax = rpx + int(arrow_len * math.cos(-ryaw))  # negate because y-axis is flipped
            ay = rpy + int(arrow_len * math.sin(-ryaw))
            draw.line([(rpx, rpy), (ax, ay)], fill=(255, 0, 0), width=max(2, scale // 2))

        # Add legend
        legend_y = 4 * scale
        legend_items = [
            ((255, 255, 255), "Free"),
            ((180, 180, 180), "Unknown"),
            ((0, 0, 0), "Wall"),
            ((255, 0, 0), "Robot"),
            ((0, 100, 255), "Visited"),
        ]
        for color, label in legend_items:
            draw.rectangle([w * scale - 18 * scale, legend_y, w * scale - 16 * scale, legend_y + 2 * scale], fill=color, outline=(100, 100, 100))
            draw.text((w * scale - 15 * scale, legend_y), label, fill=(0, 0, 0), font=font)
            legend_y += 3 * scale

        # Save debug image if enabled
        if self._p("save_debug_images"):
            debug_dir = self._p("debug_image_dir")
            os.makedirs(debug_dir, exist_ok=True)
            path = os.path.join(debug_dir, f"map_query_{self.query_count:04d}.png")
            img.save(path)
            self.get_logger().info(f"Debug image saved: {path}")

        # Encode to PNG bytes
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ------------------------------------------------------------------
    # VLM query
    # ------------------------------------------------------------------
    def _ensure_api_client(self) -> bool:
        """Initialize OpenAI client if not done. Return True if available."""
        if self._api_available is True:
            return True
        if self._api_available is False:
            return False

        if OpenAI is None:
            self.get_logger().error(
                "openai package not installed. Run: pip install 'openai>=1.0'"
            )
            self._api_available = False
            return False

        if Image is None:
            self.get_logger().error(
                "Pillow not installed. Run: pip install Pillow"
            )
            self._api_available = False
            return False

        env_var = self._p("api_key_env_var")
        api_key = os.environ.get(env_var, "")
        if not api_key:
            api_key = self._p("api_key")
        if not api_key:
            self.get_logger().error(
                f"API key not found. Set environment variable: export {env_var}=your_key"
            )
            self._api_available = False
            return False

        self._openai_client = OpenAI(
            api_key=api_key,
            base_url=self._p("api_base_url"),
        )
        self._api_available = True
        self.get_logger().info("Moonshot AI client initialized successfully.")
        return True

    def _query_vlm(self, robot_pose, rejection_feedback=None) -> tuple:
        """Send map image to VLM, return (x, y, reasoning) or None."""
        if not self._ensure_api_client():
            return None

        # Render map image
        png_bytes = self._render_map_image(robot_pose)
        img_b64 = base64.b64encode(png_bytes).decode("utf-8")

        # Build user message with context
        msg = self.map_msg
        context_text = (
            f"Map info: resolution={msg.info.resolution}m/cell, "
            f"size={msg.info.width}x{msg.info.height} cells, "
            f"origin=({msg.info.origin.position.x:.1f}, {msg.info.origin.position.y:.1f}). "
            f"Robot position: ({robot_pose[0]:.2f}, {robot_pose[1]:.2f}), "
            f"heading={math.degrees(robot_pose[2]):.0f}°. "
            f"Map explored: {self.known_pct:.1f}%. "
            f"Query #{self.query_count + 1}. "
            f"IMPORTANT — goal coordinates MUST be within these bounds: "
            f"x in [{self._p('goal_bounds_min_x'):.1f}, {self._p('goal_bounds_max_x'):.1f}], "
            f"y in [{self._p('goal_bounds_min_y'):.1f}, {self._p('goal_bounds_max_y'):.1f}]. "
            f"Do NOT suggest coordinates outside these ranges. "
            f"Previously visited {len(self.visited_goals)} points. "
            f"Failed goals (orange X): {len(self.failed_goals)} — "
            f"stay >1.0m from these: "
            f"{[(round(x,1), round(y,1)) for x,y in self.failed_goals[-4:]]}. "
            f"Pick a goal on free (white) space at a frontier with unknown (gray) space. "
            f"Prefer goals 3-6m from the robot for maximum coverage per move."
        )

        # Add rejection feedback from previous attempt in this cycle
        if rejection_feedback:
            context_text += f" RETRY: {rejection_feedback}"

        # Add stagnation hint if robot is stuck in one area
        if self._is_stagnating:
            min_dist = 2.5 if self._consecutive_fails < 3 else 4.0
            context_text += " " + STAGNATION_HINT.format(min_dist=min_dist)

        try:
            t0 = time.time()
            response = self._openai_client.chat.completions.create(
                model=self._p("model_name"),
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}",
                                },
                            },
                            {"type": "text", "text": context_text},
                        ],
                    },
                ],
                max_completion_tokens=self._p("max_tokens"),
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
            )
            self._last_vlm_duration = time.time() - t0
            self._total_vlm_time += self._last_vlm_duration
        except Exception as e:
            self._last_vlm_duration = time.time() - t0
            self._total_vlm_time += self._last_vlm_duration
            self.get_logger().error(f"VLM API call failed ({self._last_vlm_duration:.1f}s): {e}")
            # Back off on rate-limit / overload errors
            if "429" in str(e) or "overload" in str(e).lower():
                self._api_backoff = min(self._api_backoff + 15.0, 120.0)
                self.get_logger().warn(
                    f"API overloaded — backing off {self._api_backoff:.0f}s"
                )
            return None

        self.query_count += 1

        # Debug: log full response structure
        choice = response.choices[0] if response.choices else None
        if choice is None:
            self.get_logger().error("VLM returned no choices")
            return None
        self.get_logger().info(
            f"VLM finish_reason={choice.finish_reason}, "
            f"usage={response.usage}, "
            f"content_len={len(choice.message.content or '')}, "
            f"api_time={self._last_vlm_duration:.1f}s"
        )

        # Parse response
        content = choice.message.content or ""
        self.get_logger().info(f"VLM response: {content[:500]}")

        try:
            # Try direct JSON parse first
            result = json.loads(content)
        except json.JSONDecodeError:
            # Extract JSON from markdown code block or surrounding text
            import re
            match = re.search(r'\{[^{}]*"x"\s*:\s*[^{}]*"y"\s*:\s*[^{}]*\}', content, re.DOTALL)
            if match:
                try:
                    result = json.loads(match.group())
                except json.JSONDecodeError:
                    self.get_logger().error(f"Failed to parse extracted JSON — raw: {content[:300]}")
                    return None
            else:
                self.get_logger().error(f"No JSON found in VLM response — raw: {content[:300]}")
                return None

        try:
            x = float(result["x"])
            y = float(result["y"])
            reasoning = str(result.get("reasoning", ""))
            return (x, y, reasoning)
        except (KeyError, TypeError, ValueError) as e:
            self.get_logger().error(f"Failed to extract x/y from VLM result: {e} — parsed: {result}")
            return None

    # ------------------------------------------------------------------
    # Reachability & clearance helpers (ported from frontier explorer)
    # ------------------------------------------------------------------
    def _world_to_grid(self, wx, wy):
        """Convert world coordinates to occupancy grid indices."""
        msg = self.map_msg
        if msg is None:
            return None
        gx = int((wx - msg.info.origin.position.x) / msg.info.resolution)
        gy = int((wy - msg.info.origin.position.y) / msg.info.resolution)
        if 0 <= gx < msg.info.width and 0 <= gy < msg.info.height:
            return gx, gy
        return None

    def _get_free_mask(self):
        """Return 2D boolean mask of free cells from the occupancy grid."""
        msg = self.map_msg
        data = np.array(msg.data, dtype=np.int8).reshape(
            (msg.info.height, msg.info.width)
        )
        return data == 0

    def _get_passable_mask(self):
        """Return 2D boolean mask of passable cells (free + unknown, not walls)."""
        msg = self.map_msg
        data = np.array(msg.data, dtype=np.int8).reshape(
            (msg.info.height, msg.info.width)
        )
        # Free (0) and unknown (-1) are passable; occupied (>0) is not
        return data <= 0

    def _nearest_free_seed(self, free, start_gx, start_gy):
        """Find nearest free cell to the given grid position for BFS seeding."""
        height, width = free.shape
        start_gx = max(0, min(start_gx, width - 1))
        start_gy = max(0, min(start_gy, height - 1))
        if free[start_gy, start_gx]:
            return start_gx, start_gy
        search_radius = 20
        best = None
        best_dist = math.inf
        for radius in range(1, search_radius + 1):
            for gy in range(max(0, start_gy - radius),
                            min(height, start_gy + radius + 1)):
                for gx in range(max(0, start_gx - radius),
                                min(width, start_gx + radius + 1)):
                    if not free[gy, gx]:
                        continue
                    dist = math.hypot(gx - start_gx, gy - start_gy)
                    if dist < best_dist:
                        best = (gx, gy)
                        best_dist = dist
            if best is not None:
                return best
        return None

    def _compute_reachable_mask(self, robot_pose):
        """BFS flood-fill from robot through passable cells (free + unknown).
        Only occupied/wall cells block. Cached per map update."""
        if self._reachable_cache is not None:
            return self._reachable_cache
        passable = self._get_passable_mask()
        free = self._get_free_mask()
        robot_grid = self._world_to_grid(robot_pose[0], robot_pose[1])
        if robot_grid is None:
            return None
        seed = self._nearest_free_seed(free, robot_grid[0], robot_grid[1])
        if seed is None:
            return None
        height, width = passable.shape
        reachable = np.zeros_like(passable, dtype=bool)
        queue = deque([seed])
        reachable[seed[1], seed[0]] = True
        while queue:
            gx, gy = queue.popleft()
            for dy, dx in NEIGHBORS_8:
                nx, ny = gx + dx, gy + dy
                if nx < 0 or ny < 0 or ny >= height or nx >= width:
                    continue
                if reachable[ny, nx] or not passable[ny, nx]:
                    continue
                reachable[ny, nx] = True
                queue.append((nx, ny))
        self._reachable_cache = reachable
        return reachable

    def _is_goal_reachable(self, goal_x, goal_y, robot_pose):
        """Check if goal is reachable from robot (not blocked by walls)."""
        reachable = self._compute_reachable_mask(robot_pose)
        if reachable is None:
            return False
        goal_grid = self._world_to_grid(goal_x, goal_y)
        if goal_grid is None:
            return False
        goal_gx, goal_gy = goal_grid
        height, width = reachable.shape
        # Check goal cell and nearby cells (within ~0.5m at 0.05m resolution)
        search_r = 10
        for dy in range(-search_r, search_r + 1):
            for dx in range(-search_r, search_r + 1):
                nx, ny = goal_gx + dx, goal_gy + dy
                if 0 <= nx < width and 0 <= ny < height and reachable[ny, nx]:
                    return True
        return False

    def _goal_clearance(self, goal_x, goal_y):
        """Measure clearance from occupied cells around goal. Higher = more open.
        Unknown cells are NOT treated as obstacles (frontier goals are expected
        to be at the free/unknown boundary)."""
        msg = self.map_msg
        if msg is None:
            return 0
        goal_grid = self._world_to_grid(goal_x, goal_y)
        if goal_grid is None:
            return 0
        passable = self._get_passable_mask()
        gx, gy = goal_grid
        height, width = passable.shape
        max_radius = 10
        clearance = 0
        for radius in range(1, max_radius + 1):
            for ny in range(max(0, gy - radius), min(height, gy + radius + 1)):
                for nx in range(max(0, gx - radius), min(width, gx + radius + 1)):
                    if max(abs(nx - gx), abs(ny - gy)) != radius:
                        continue
                    if not passable[ny, nx]:
                        return clearance
            clearance = radius
        return clearance

    # ------------------------------------------------------------------
    # Goal validation
    # ------------------------------------------------------------------
    def _too_close_to_failed(self, x, y, radius=0.5) -> bool:
        """Return True if (x,y) is within *radius* of a recent failed goal.

        Only the last 3 failed goals count — older ones are forgotten so that
        accumulated failures don't create an impenetrable exclusion zone.
        """
        recent_failed = self.failed_goals[-6:]
        for fx, fy in recent_failed:
            if math.hypot(x - fx, y - fy) < radius:
                return True
        return False

    def _too_close_to_visited(self, x, y, radius=1.0) -> bool:
        """Return True if (x,y) is within *radius* of a recently visited goal."""
        recent = self.visited_goals[-6:]  # last 6 visited
        for vx, vy in recent:
            if math.hypot(x - vx, y - vy) < radius:
                return True
        return False

    def _update_stagnation(self):
        """Detect if exploration coverage has plateaued."""
        self._coverage_history.append((self.query_count, self.known_pct))
        if len(self._coverage_history) > self._stagnation_window:
            old_pct = self._coverage_history[-self._stagnation_window][1]
            gain = self.known_pct - old_pct
            self._is_stagnating = gain < self._stagnation_threshold
            if self._is_stagnating:
                self.get_logger().warn(
                    f"Stagnation detected: only {gain:.1f}% gain in last "
                    f"{self._stagnation_window} queries"
                )
        else:
            self._is_stagnating = False

    def _update_position_stagnation(self, robot_pose):
        """Detect if the robot has been physically stuck in one place."""
        now = self._now_sec()
        x, y = robot_pose[0], robot_pose[1]

        if self._last_position is None:
            self._last_position = (x, y)
            self._last_moved_time = now
            return

        dist = math.hypot(x - self._last_position[0], y - self._last_position[1])
        if dist >= self._pos_stagnation_threshold:
            self._last_position = (x, y)
            self._last_moved_time = now
        elif now - self._last_moved_time > self._pos_stagnation_timeout:
            if not self._is_stagnating:
                self.get_logger().warn(
                    f"Position stagnation: robot hasn't moved >{self._pos_stagnation_threshold}m "
                    f"in {now - self._last_moved_time:.0f}s — forcing distant goal"
                )
            self._is_stagnating = True

    def _validate_goal(self, x, y, robot_pose) -> bool:
        """Check if a goal is within bounds and reachable."""
        # Bounds check
        if not (self._p("goal_bounds_min_x") <= x <= self._p("goal_bounds_max_x")):
            self.get_logger().warn(f"Goal x={x:.2f} out of bounds")
            return False
        if not (self._p("goal_bounds_min_y") <= y <= self._p("goal_bounds_max_y")):
            self.get_logger().warn(f"Goal y={y:.2f} out of bounds")
            return False

        # Proximity to failed goals
        if self._too_close_to_failed(x, y, radius=1.0):
            self.get_logger().warn(f"Goal ({x:.2f},{y:.2f}) too close to a failed goal")
            return False

        # If stagnating, reject goals too close to recent visited goals
        if self._is_stagnating and self._too_close_to_visited(x, y, radius=2.0):
            self.get_logger().warn(f"Goal ({x:.2f},{y:.2f}) too close to recent visited goal (stagnating)")
            return False

        # Distance check — increase minimum when stagnating
        dx = x - robot_pose[0]
        dy = y - robot_pose[1]
        dist = math.sqrt(dx * dx + dy * dy)
        effective_min = self._p("min_goal_distance")
        if self._consecutive_fails >= 2:
            effective_min = max(effective_min, 2.5)
        if self._is_stagnating:
            effective_min = max(effective_min, 2.0)
        if dist < effective_min:
            self.get_logger().warn(
                f"Goal too close: {dist:.2f}m (min={effective_min:.1f}m)"
            )
            return False
        if dist > self._p("max_goal_distance"):
            self.get_logger().warn(f"Goal too far: {dist:.2f}m")
            return False

        # Check map cell at goal — should not be occupied
        msg = self.map_msg
        mx = int((x - msg.info.origin.position.x) / msg.info.resolution)
        my = int((y - msg.info.origin.position.y) / msg.info.resolution)
        if 0 <= mx < msg.info.width and 0 <= my < msg.info.height:
            idx = my * msg.info.width + mx
            cell = msg.data[idx]
            if cell > 50:  # occupied
                self.get_logger().warn(f"Goal ({x:.2f},{y:.2f}) is in occupied space (cell={cell})")
                return False

        # Reachability check — BFS flood-fill from robot through free space
        if not self._is_goal_reachable(x, y, robot_pose):
            self.get_logger().warn(
                f"Goal ({x:.2f},{y:.2f}) not reachable from robot via free space"
            )
            return False

        # Clearance check — reject goals too close to walls
        clearance = self._goal_clearance(x, y)
        if clearance < 3:
            self.get_logger().warn(
                f"Goal ({x:.2f},{y:.2f}) insufficient clearance ({clearance} cells)"
            )
            return False

        return True

    def _find_nearest_free_cell(self, x, y) -> tuple:
        """If goal is not on free space, find nearest free cell within 2.5m."""
        msg = self.map_msg
        res = msg.info.resolution
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y
        search_radius = int(2.5 / res)

        cx = int((x - ox) / res)
        cy = int((y - oy) / res)

        best_dist = float("inf")
        best = None
        for dy in range(-search_radius, search_radius + 1):
            for dx in range(-search_radius, search_radius + 1):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < msg.info.width and 0 <= ny < msg.info.height:
                    idx = ny * msg.info.width + nx
                    if msg.data[idx] == 0:  # free
                        d = dx * dx + dy * dy
                        if d < best_dist:
                            best_dist = d
                            best = (ox + (nx + 0.5) * res, oy + (ny + 0.5) * res)
        return best

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def _send_nav_goal(self, x, y):
        """Send a NavigateToPose goal to Nav2."""
        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("Nav2 action server not available")
            return False

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = self._p("map_frame")
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.position.z = 0.0

        # Face toward the goal from current position
        robot_pose = self._current_robot_pose()
        if robot_pose:
            yaw = math.atan2(y - robot_pose[1], x - robot_pose[0])
        else:
            yaw = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.get_logger().info(f"Sending Nav2 goal: ({x:.2f}, {y:.2f})")
        send_future = self.nav_client.send_goal_async(goal_msg)
        send_future.add_done_callback(self._goal_response_cb)
        return True

    def _goal_response_cb(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self._consecutive_rejects += 1
            backoff = min(self._consecutive_rejects * 5.0, 30.0)
            self.get_logger().warn(
                f"Nav2 goal rejected (async) — reject #{self._consecutive_rejects}, "
                f"backing off {backoff:.0f}s before next query"
            )
            self._api_backoff = max(self._api_backoff, backoff)
            self.last_query_time = self._now_sec()  # reset timer for backoff
            self.state = "idle"
            return
        # Goal accepted — Nav2 is working, reset rejection counter
        self._consecutive_rejects = 0
        self._nav2_ready = True
        self._goal_handle = goal_handle
        if self.current_goal:
            self.visited_goals.append(self.current_goal)
        gen = self._goal_gen  # capture current generation
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(lambda f: self._goal_result_cb(f, gen))

    def _goal_result_cb(self, future, gen):
        # Ignore stale callbacks from cancelled goals
        if gen != self._goal_gen:
            self.get_logger().info(
                f"Ignoring stale goal result (gen={gen}, current={self._goal_gen})"
            )
            return
        result = future.result()
        if result.status == 4:  # SUCCEEDED
            self.get_logger().info(
                f"Reached goal ({self.current_goal[0]:.2f}, {self.current_goal[1]:.2f})"
            )
            # Clear failed goals near this success — they may have been
            # temporary failures and the area is now reachable.
            if self.current_goal and self.failed_goals:
                sx, sy = self.current_goal
                before = len(self.failed_goals)
                self.failed_goals = [
                    (fx, fy) for fx, fy in self.failed_goals
                    if math.hypot(fx - sx, fy - sy) > 2.0
                ]
                cleared = before - len(self.failed_goals)
                if cleared:
                    self.get_logger().info(
                        f"Cleared {cleared} stale failed goal(s) near success"
                    )
            self.state = "goal_reached"
        else:
            self.get_logger().warn(f"Nav2 goal ended with status {result.status}")
            # Move from visited to failed
            if self.current_goal and self.current_goal in self.visited_goals:
                self.visited_goals.remove(self.current_goal)
            if self.current_goal:
                self.failed_goals.append(self.current_goal)
            self.state = "goal_failed"

    def _cancel_nav_goal(self):
        if self._goal_handle is not None:
            self.get_logger().info("Cancelling current Nav2 goal")
            self._goal_handle.cancel_goal_async()
            self._goal_handle = None
            self._goal_gen += 1  # invalidate pending result callbacks

    # ------------------------------------------------------------------
    # Final exploration summary
    # ------------------------------------------------------------------
    def _log_final_summary(self, reason: str, elapsed: float):
        """Log and publish a comprehensive exploration summary."""
        avg_vlm = (self._total_vlm_time / self.query_count) if self.query_count > 0 else 0.0
        reason_label = {
            "complete": "EXPLORATION COMPLETE",
            "timeout": "TIME LIMIT REACHED",
            "query_limit": "QUERY LIMIT REACHED",
        }.get(reason, reason.upper())

        summary = (
            f"=== {reason_label} ===\n"
            f"  Total time:       {elapsed:.0f}s ({elapsed/60:.1f}min)\n"
            f"  VLM queries:      {self.query_count}\n"
            f"  Total VLM time:   {self._total_vlm_time:.1f}s "
            f"(avg {avg_vlm:.1f}s/query)\n"
            f"  Coverage:         {self.known_pct:.1f}%\n"
            f"  Known area:       {self.known_area_m2:.1f}m²\n"
            f"  Goals reached:    {len(self.visited_goals)}\n"
            f"  Goals failed:     {len(self.failed_goals)}"
        )
        self.get_logger().info(summary)

        status = (
            f"[{elapsed:.0f}s] {reason_label} | "
            f"{self.known_pct:.1f}% ({self.known_area_m2:.1f}m²) | "
            f"{self.query_count} queries (avg {avg_vlm:.1f}s) | "
            f"{len(self.visited_goals)} reached, {len(self.failed_goals)} failed"
        )
        self._publish_status(status)

    # ------------------------------------------------------------------
    # Main step function
    # ------------------------------------------------------------------
    def _step(self):
        now = self._now_sec()

        # ---- Startup delay ----
        if self.start_time is None:
            self.start_time = now
        if now - self.start_time < self._p("startup_delay"):
            return

        # ---- Waiting for map ----
        if self.map_msg is None:
            if self.state != "waiting_for_map":
                self.state = "waiting_for_map"
                self._publish_status("Waiting for map...")
            return

        # ---- Wait for Nav2 action server ----
        if not self._nav2_ready:
            if self.nav_client.wait_for_server(timeout_sec=0):
                self._nav2_ready = True
                self.get_logger().info("Nav2 action server is ready")
            else:
                elapsed_wait = now - self.start_time
                if int(elapsed_wait) % 10 == 0:  # log every ~10s
                    self._publish_status(
                        f"Waiting for Nav2 action server... ({elapsed_wait:.0f}s)"
                    )
                return

        # ---- Check completion ----
        min_area = self._p("min_known_area")
        if self.known_pct >= self._p("completion_threshold") and self.known_area_m2 >= min_area:
            if self.state != "complete":
                self.state = "complete"
                self._cancel_nav_goal()
                elapsed = now - self.start_time
                self._log_final_summary("complete", elapsed)
            return
        # Guard: don't treat tiny initial maps as "complete"
        if self.known_pct >= self._p("completion_threshold") and self.known_area_m2 < min_area:
            if self.state not in ("navigating", "querying_vlm"):
                self.get_logger().info(
                    f"Map {self.known_pct:.1f}% known but only {self.known_area_m2:.1f}m² "
                    f"(need {min_area:.0f}m²) — continuing exploration"
                )

        # ---- Check time budget ----
        elapsed = now - self.start_time
        if elapsed > self._p("max_exploration_time"):
            if self.state != "timeout":
                self.state = "timeout"
                self._cancel_nav_goal()
                self._log_final_summary("timeout", elapsed)
            return

        # ---- Check query budget ----
        if self.query_count >= self._p("max_queries"):
            if self.state != "query_limit":
                self.state = "query_limit"
                self._cancel_nav_goal()
                self._log_final_summary("query_limit", elapsed)
            return

        # ---- Get robot pose ----
        robot_pose = self._current_robot_pose()
        if robot_pose is None:
            return

        # ---- Position-based stagnation check ----
        self._update_position_stagnation(robot_pose)

        # ---- State machine ----
        if self.state in ("waiting_for_map", "goal_reached", "goal_failed", "idle"):
            # Track stagnation and consecutive failures
            if self.state == "goal_reached":
                self._consecutive_fails = 0
                self._update_stagnation()
            elif self.state == "goal_failed":
                self._consecutive_fails += 1
                self._update_stagnation()
                if self._consecutive_fails >= 2:
                    self.get_logger().warn(
                        f"{self._consecutive_fails} consecutive failures — "
                        f"forcing stagnation mode for distant goal"
                    )
                    self._is_stagnating = True

            # Time to query VLM for next goal
            query_delay = self._p("vlm_query_interval") + self._api_backoff
            if now - self.last_query_time < query_delay:
                if self._api_backoff > 0:
                    remaining = query_delay - (now - self.last_query_time)
                    # Log once at the start of each backoff period (when remaining ≈ backoff)
                    if abs(remaining - self._api_backoff) < 3.0:
                        self.get_logger().info(
                            f"API backoff active: {self._api_backoff:.0f}s"
                        )
                return  # rate limit / backoff

            self.state = "querying_vlm"
            self._publish_status(
                f"[{elapsed:.0f}s] Querying VLM (#{self.query_count + 1})... "
                f"Known: {self.known_pct:.1f}% ({self.known_area_m2:.1f}m²)"
            )

            rejection_feedback = None
            max_vlm_retries = 2
            goal_valid = False

            for attempt in range(max_vlm_retries + 1):
                result = self._query_vlm(robot_pose, rejection_feedback=rejection_feedback)
                if result is None:
                    self.get_logger().warn("VLM returned no result, will retry")
                    self.state = "idle"
                    self.last_query_time = now
                    return

                gx, gy, reasoning = result
                self._api_backoff = 0.0  # reset backoff on success
                self.last_vlm_reasoning = reasoning
                self.get_logger().info(
                    f"VLM suggests ({gx:.2f}, {gy:.2f}): {reasoning}"
                )

                # Clamp coordinates into bounds (with 0.3m margin) so
                # slightly out-of-bounds VLM suggestions are auto-fixed.
                margin = 0.3
                gx_clamped = max(self._p("goal_bounds_min_x") + margin,
                                 min(gx, self._p("goal_bounds_max_x") - margin))
                gy_clamped = max(self._p("goal_bounds_min_y") + margin,
                                 min(gy, self._p("goal_bounds_max_y") - margin))
                if (gx_clamped, gy_clamped) != (gx, gy):
                    self.get_logger().info(
                        f"Clamped goal ({gx:.2f},{gy:.2f}) → ({gx_clamped:.2f},{gy_clamped:.2f})"
                    )
                    gx, gy = gx_clamped, gy_clamped

                # Validate goal
                if self._validate_goal(gx, gy, robot_pose):
                    goal_valid = True
                    break

                # Try to find nearest free cell as fallback
                adjusted = self._find_nearest_free_cell(gx, gy)
                if adjusted and self._validate_goal(adjusted[0], adjusted[1], robot_pose):
                    gx, gy = adjusted
                    self.get_logger().info(
                        f"Adjusted goal to nearest free cell: ({gx:.2f}, {gy:.2f})"
                    )
                    goal_valid = True
                    break

                # Prepare rejection feedback for VLM retry
                if attempt < max_vlm_retries:
                    rejection_feedback = (
                        f"Your previous suggestion ({gx:.2f},{gy:.2f}) was rejected "
                        f"because it is not reachable through connected free space "
                        f"or is too close to walls/obstacles. Pick a DIFFERENT goal "
                        f"on open white space, connected to the robot via wide white "
                        f"corridors. Avoid the area around ({gx:.1f},{gy:.1f})."
                    )
                    self.get_logger().info(
                        f"VLM goal rejected, retrying ({attempt + 1}/{max_vlm_retries})"
                    )

            if not goal_valid:
                self.get_logger().warn(
                    f"VLM goal invalid after {max_vlm_retries + 1} attempts"
                )
                self.state = "idle"
                self.last_query_time = now
                return

            # Send navigation goal
            self.current_goal = (gx, gy)
            self.last_query_time = now
            self._goal_gen += 1  # new generation for this goal

            if self._send_nav_goal(gx, gy):
                # Don't add to visited yet — wait for _goal_response_cb to
                # confirm acceptance before marking the goal as visited.
                self.state = "navigating"
                self.nav_start_time = now
                self._nav_wall_start = time.time()
                self._publish_status(
                    f"[{elapsed:.0f}s] Navigating to ({gx:.2f}, {gy:.2f}). "
                    f"Reason: {reasoning}. Known: {self.known_pct:.1f}% "
                    f"({self.known_area_m2:.1f}m²) | VLM took {self._last_vlm_duration:.1f}s"
                )
            else:
                # Nav2 action server not available.
                self.get_logger().warn(f"Nav2 not available for goal ({gx:.2f},{gy:.2f}), skipping")
                self.state = "idle"

        elif self.state == "navigating":
            # Use full configured timeout — distant goals (stagnation) need
            # MORE time, not less, especially with slow sim.
            timeout = self._p("navigation_timeout")

            sim_elapsed = now - self.nav_start_time
            wall_elapsed = time.time() - self._nav_wall_start if self._nav_wall_start else 0.0
            # Use whichever is greater — handles sim time jumps/freezes
            nav_elapsed = max(sim_elapsed, wall_elapsed)

            if nav_elapsed > timeout:
                self.get_logger().warn(
                    f"Navigation timeout after {nav_elapsed:.0f}s "
                    f"(sim={sim_elapsed:.0f}s, wall={wall_elapsed:.0f}s)"
                )
                self._cancel_nav_goal()
                # Move from visited to failed so VLM avoids this area
                if self.current_goal and self.current_goal in self.visited_goals:
                    self.visited_goals.remove(self.current_goal)
                if self.current_goal:
                    self.failed_goals.append(self.current_goal)
                self.state = "goal_failed"

        elif self.state == "querying_vlm":
            pass  # waiting for VLM response (handled synchronously above)


def main(args=None):
    rclpy.init(args=args)
    node = VlmExplorationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
