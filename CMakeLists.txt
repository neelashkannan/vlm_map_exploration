cmake_minimum_required(VERSION 3.8)
project(vlm_map_exploration)

find_package(ament_cmake REQUIRED)

# Install Python scripts as executables
install(PROGRAMS
  scripts/vlm_exploration_node.py
  DESTINATION lib/${PROJECT_NAME}
)

# Install config and launch directories
install(DIRECTORY config/ DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch)

ament_package()
