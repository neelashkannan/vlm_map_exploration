"""Minimal launch file for VLM exploration node.

This launches ONLY the VLM exploration node with its configuration.
It assumes that SLAM Toolbox, Nav2, and a robot stack (Gazebo or real)
are already running externally.

Usage:
  ros2 launch vlm_map_exploration vlm_exploration.launch.py
  ros2 launch vlm_map_exploration vlm_exploration.launch.py use_sim_time:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory("vlm_map_exploration")

    vlm_config = os.path.join(pkg_dir, "config", "vlm_exploration.yaml")

    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use simulation time (set false for real robot)",
            ),
            Node(
                package="vlm_map_exploration",
                executable="vlm_exploration_node.py",
                name="vlm_exploration",
                output="screen",
                parameters=[
                    vlm_config,
                    {"use_sim_time": use_sim_time},
                ],
            ),
        ]
    )
