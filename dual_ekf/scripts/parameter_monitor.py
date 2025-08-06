#!/usr/bin/env python3

"""
Parameter Monitor Script for Dual EKF

This script demonstrates how to subscribe to and monitor the VehicleParameters
message published by the Dual EKF node. It provides real-time monitoring
of parameter estimates and their uncertainties.

Usage:
    ros2 run dual_ekf parameter_monitor.py

Author: Mohammed Azab <mohammed@azab.io>
License: MIT
"""

import rclpy
from rclpy.node import Node
from giu_f1t_interfaces.msg import VehicleParameters
import time


class ParameterMonitor(Node):
    """Monitor and display Dual EKF parameter estimates."""

    def __init__(self):
        super().__init__('parameter_monitor')
        
        # Subscribe to parameter estimates
        self.subscription = self.create_subscription(
            VehicleParameters,
            '/dual_ekf/params',
            self.parameter_callback,
            10
        )
        
        # Statistics tracking
        self.message_count = 0
        self.start_time = time.time()
        self.last_update_count = 0
        
        self.get_logger().info("🔍 Parameter Monitor started")
        self.get_logger().info("📊 Monitoring /dual_ekf/params topic...")

    def parameter_callback(self, msg: VehicleParameters):
        """Handle incoming parameter messages."""
        
        self.message_count += 1
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        # Clear screen for real-time display
        print("\033[2J\033[H")  # ANSI escape codes to clear screen and move cursor to top
        
        print("=" * 80)
        print("🚗 DUAL EKF PARAMETER MONITOR")
        print("=" * 80)
        print(f"📅 Time: {time.strftime('%H:%M:%S')}")
        print(f"📊 Messages received: {self.message_count}")
        print(f"⏱️  Elapsed time: {elapsed_time:.1f}s")
        print(f"📈 Message rate: {self.message_count / elapsed_time:.2f} Hz")
        print()
        
        print("🔧 PARAMETER ESTIMATES:")
        print("-" * 40)
        print(f"🏎️  Wheelbase:              {msg.wheelbase:.4f} ± {msg.wheelbase_variance**0.5:.4f} m")
        print(f"🔄 Front Cornering Stiff:   {msg.front_cornering_stiffness:.3f} ± {msg.front_cornering_variance**0.5:.3f} N/rad")
        print(f"🔄 Rear Cornering Stiff:    {msg.rear_cornering_stiffness:.3f} ± {msg.rear_cornering_variance**0.5:.3f} N/rad")
        print(f"💨 Drag Coefficient:        {msg.drag_coefficient:.4f} ± {msg.drag_variance**0.5:.4f}")
        print()
        
        print("📈 ADAPTATION STATUS:")
        print("-" * 40)
        print(f"🔄 Parameter Updates:       {msg.update_count}")
        print(f"⚡ Adaptation Rate:         {msg.adaptation_rate:.3f} Hz")
        print(f"📊 Innovation Magnitude:    {msg.innovation_magnitude:.6f}")
        
        if msg.update_count > self.last_update_count:
            print(f"🆕 Last Update:             {msg.last_update_time:.3f}s ago")
            self.last_update_count = msg.update_count
        else:
            print("⏸️  No recent updates")
        
        print()
        
        # Parameter quality assessment
        print("🎯 PARAMETER QUALITY:")
        print("-" * 40)
        
        # Wheelbase quality
        wb_uncertainty = msg.wheelbase_variance**0.5
        if wb_uncertainty < 0.01:
            wb_quality = "🟢 Excellent"
        elif wb_uncertainty < 0.05:
            wb_quality = "🟡 Good"
        else:
            wb_quality = "🔴 Poor"
        print(f"Wheelbase Quality:          {wb_quality}")
        
        # Cornering stiffness quality
        cf_uncertainty = msg.front_cornering_variance**0.5
        if cf_uncertainty < 0.5:
            cf_quality = "🟢 Excellent"
        elif cf_uncertainty < 2.0:
            cf_quality = "🟡 Good"
        else:
            cf_quality = "🔴 Poor"
        print(f"Cornering Stiffness:        {cf_quality}")
        
        # Drag coefficient quality
        cd_uncertainty = msg.drag_variance**0.5
        if cd_uncertainty < 0.01:
            cd_quality = "🟢 Excellent"
        elif cd_uncertainty < 0.05:
            cd_quality = "🟡 Good"
        else:
            cd_quality = "🔴 Poor"
        print(f"Drag Coefficient:           {cd_quality}")
        
        print()
        print("Press Ctrl+C to exit...")


def main(args=None):
    """Main function."""
    rclpy.init(args=args)
    
    try:
        monitor = ParameterMonitor()
        rclpy.spin(monitor)
    except KeyboardInterrupt:
        print("\n🛑 Parameter Monitor stopped by user")
    finally:
        if 'monitor' in locals():
            monitor.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
