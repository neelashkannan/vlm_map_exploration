# VLM Map Exploration

A ROS2 package for autonomous map exploration using Vision-Language Models (VLMs). Instead of traditional frontier-based exploration, this node renders the occupancy grid map as an annotated image and sends it to a multimodal VLM (e.g., Moonshot AI's Kimi K2.5) to intelligently select the next exploration goal.

## How It Works

1. **Map Rendering** — Converts the live OccupancyGrid into an annotated PNG image with robot pose, visited/failed goals, coordinate axes, and legend
2. **VLM Query** — Sends the map image + context to a vision-language model via an OpenAI-compatible API
3. **Goal Validation** — Multi-stage validation pipeline:
   - Bounds checking
   - BFS reachability (flood-fill through passable cells)
   - Wall clearance validation
   - Proximity checks against failed/visited goals
4. **Navigation** — Sends validated goals to Nav2's `NavigateToPose` action
5. **Retry & Recovery** — If a goal is rejected, sends rejection feedback back to the VLM for a better suggestion. Includes stagnation detection (both coverage-based and position-based)

## Prerequisites

### ROS2 Dependencies
- ROS2 Humble (or later)
- Nav2 (navigation stack)
- SLAM Toolbox (or any mapper publishing `/map`)
- tf2_ros

### Python Dependencies
```bash
pip install 'openai>=1.0' Pillow numpy
```

### API Key
Set your VLM API key as an environment variable:
```bash
export MOONSHOT_API_KEY="your-api-key-here"
```

The default configuration uses [Moonshot AI's Kimi K2.5](https://www.moonshot.ai/), but any OpenAI-compatible multimodal API works — just update `api_base_url` and `model_name` in the config.

## Installation

```bash
# Clone into your colcon workspace
cd ~/your_ros2_ws/src
git clone https://github.com/neelashkannan/vlm_map_exploration.git

# Install dependencies
cd ~/your_ros2_ws
rosdep install --from-paths src --ignore-src -y

# Build
colcon build --packages-select vlm_map_exploration --symlink-install

# Source
source install/setup.bash
```

## Usage

This package provides **only** the VLM exploration node. You need to have SLAM, Nav2, and your robot stack running separately.

### Launch the VLM exploration node
```bash
# With simulation time (Gazebo)
ros2 launch vlm_map_exploration vlm_exploration.launch.py use_sim_time:=true

# With real robot
ros2 launch vlm_map_exploration vlm_exploration.launch.py use_sim_time:=false
```

### Run the node directly
```bash
ros2 run vlm_map_exploration vlm_exploration_node.py --ros-args \
  --params-file $(ros2 pkg prefix vlm_map_exploration)/share/vlm_map_exploration/config/vlm_exploration.yaml
```

## Configuration

Edit `config/vlm_exploration.yaml` to tune:

| Parameter | Default | Description |
|---|---|---|
| `api_base_url` | `https://api.moonshot.ai/v1` | VLM API endpoint |
| `model_name` | `kimi-k2.5` | Model to use |
| `api_key_env_var` | `MOONSHOT_API_KEY` | Env var name for API key |
| `vlm_query_interval` | `2.0` | Min seconds between queries |
| `navigation_timeout` | `90.0` | Per-goal navigation timeout (s) |
| `completion_threshold` | `95.0` | Stop at this % map coverage |
| `max_exploration_time` | `900.0` | Hard time limit (s) |
| `max_queries` | `100` | Max API calls per run |
| `goal_bounds_min/max_x/y` | Restaurant defaults | Goal coordinate bounds |
| `image_scale` | `4` | Pixels per map cell for rendering |
| `save_debug_images` | `true` | Save annotated map PNGs to disk |

## ROS2 Interface

### Subscribed Topics
| Topic | Type | Description |
|---|---|---|
| `/map` | `nav_msgs/OccupancyGrid` | Occupancy grid from SLAM |

### Published Topics
| Topic | Type | Description |
|---|---|---|
| `/vlm_exploration/status` | `std_msgs/String` | Exploration status updates |
| `/vlm_exploration/goal_markers` | `visualization_msgs/MarkerArray` | Goal visualization markers |

### Action Clients
| Action | Type | Description |
|---|---|---|
| `navigate_to_pose` | `nav2_msgs/NavigateToPose` | Nav2 navigation goals |

### TF Frames
- Reads: `map` → `base_footprint` transform

## Architecture

```
┌─────────────┐     /map      ┌─────────────────────┐
│ SLAM Toolbox ├──────────────►│                     │
└─────────────┘               │  VLM Exploration    │
                              │  Node               │
┌─────────────┐  TF (map→    │                     │   navigate_to_pose
│ Robot / Sim  ├──base_foot)──►│  1. Render map PNG  ├──────────────────►┌──────┐
└─────────────┘               │  2. Query VLM       │                   │ Nav2 │
                              │  3. Validate goal   │◄──────────────────┤      │
                              │  4. Send to Nav2    │   result/feedback │      │
                              └─────────────────────┘                   └──────┘
```

## License

MIT
