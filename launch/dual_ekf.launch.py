#!/usr/bin/env python3

"""
Launch file for Dual Extended Kalman Filter Node

This launch file starts the Dual EKF node with configurable parameters
from YAML config files for integration with the F1TENTH autonomous racing stack.

Author: Mohammed Azab <mohammed@azab.io>
License: MIT
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Generate launch description for Dual EKF node."""

    # Package directory
    pkg_dir = FindPackageShare('dual_ekf')

    # Declare launch arguments
    config_arg = DeclareLaunchArgument(
        'config',
        default_value='dual_ekf_params',
        description='Configuration file name (without .yaml extension)'
    )

    debug_arg = DeclareLaunchArgument(
        'debug',
        default_value='false',
        description='Enable debug mode'
    )

    # Get configuration file path
    config_file = PathJoinSubstitution([
        pkg_dir,
        'config',
        [LaunchConfiguration('config'), '.yaml']
    ])

    # Dual EKF node
    dual_ekf_node = Node(
        package='dual_ekf',
        executable='dual_ekf_node',
        name='dual_ekf_node',
        output='screen',
        parameters=[
            config_file,
            {
                'debug_mode': LaunchConfiguration('debug')
            }
        ]
    )

    return LaunchDescription([
        config_arg,
        debug_arg,
        dual_ekf_node
    ])
