"""Web console for the chili harvester.

  ros2 launch chili_harvest chili_console.launch.py
  ros2 launch chili_harvest chili_console.launch.py host:=0.0.0.0   # open from a laptop/phone too

Then open http://localhost:8080 on the robot PC.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    params = os.path.join(get_package_share_directory('chili_harvest'), 'config',
                          'chili_params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('host', default_value='127.0.0.1'),
        DeclareLaunchArgument('port', default_value='8080'),
        Node(package='chili_harvest', executable='chili_console', name='chili_console',
             output='screen',
             parameters=[params, {
                 'host': LaunchConfiguration('host'),
                 'port': ParameterValue(LaunchConfiguration('port'), value_type=int)}]),
    ])
