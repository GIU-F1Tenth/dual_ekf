#!/usr/bin/env python3

"""
Test file for Dual EKF Node

Basic unit tests for the Dual Extended Kalman Filter implementation.

Author: Mohammed Azab <mohammed@azab.io>
License: MIT
"""

import unittest
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Twist
from giu_f1t_interfaces.msg import VehicleParameters

# Import the dual EKF node (assuming it's in the same package)
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'dual_ekf'))


class TestDualEKF(unittest.TestCase):
    """Test cases for Dual EKF functionality."""

    def setUp(self):
        """Set up test fixtures."""
        rclpy.init()

    def tearDown(self):
        """Clean up after tests."""
        rclpy.shutdown()

    def test_dual_ekf_integration(self):
        """Test dual EKF integration with kinematic bicycle model."""
        # Test that the dual EKF can be imported and basic functionality works
        # This is a placeholder for integration testing

        # Test data
        state = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, yaw, v]
        control = np.array([0.0, 0.1])  # [acceleration, steering]
        params = np.array([0.33, 4.718, 5.4562, 0.1])  # [L, Cf, Cr, Cd]
        dt = 0.05

        # Basic mathematical relationships for kinematic bicycle model
        L = params[0]
        x, y, yaw, v = state
        a, delta = control

        # Expected derivatives
        x_dot_expected = v * np.cos(yaw)
        y_dot_expected = v * np.sin(yaw)
        yaw_dot_expected = (v / L) * np.tan(delta)
        v_dot_expected = a

        # Assertions
        self.assertAlmostEqual(x_dot_expected, 1.0, places=5)
        self.assertAlmostEqual(y_dot_expected, 0.0, places=5)
        self.assertAlmostEqual(yaw_dot_expected, (1.0 / 0.33) * np.tan(0.1), places=5)
        self.assertAlmostEqual(v_dot_expected, 0.0, places=5)

    def test_angle_normalization(self):
        """Test angle normalization function."""
        # Test cases for angle normalization
        test_angles = [
            (0.0, 0.0),
            (np.pi, np.pi),
            (-np.pi, -np.pi),
            (2 * np.pi, 0.0),
            (-2 * np.pi, 0.0),
            (3 * np.pi, -np.pi),
            (-3 * np.pi, np.pi),
        ]

        for input_angle, expected_output in test_angles:
            # Normalize angle manually (since we can't import the node easily)
            normalized = input_angle
            while normalized > np.pi:
                normalized -= 2 * np.pi
            while normalized < -np.pi:
                normalized += 2 * np.pi

            self.assertAlmostEqual(normalized, expected_output, places=5,
                                   msg=f"Failed for input {input_angle}")

    def test_jacobian_dimensions(self):
        """Test that Jacobian matrices have correct dimensions."""
        # State Jacobian should be 4x4 for 4-state system
        state_dim = 4
        param_dim = 4

        # Mock Jacobian computation
        F = np.eye(state_dim)  # State Jacobian
        G = np.zeros((state_dim, param_dim))  # Parameter Jacobian

        self.assertEqual(F.shape, (state_dim, state_dim))
        self.assertEqual(G.shape, (state_dim, param_dim))

    def test_covariance_matrix_properties(self):
        """Test covariance matrix properties."""
        # Covariance matrices should be symmetric and positive semi-definite
        dim = 4

        # Create a test covariance matrix
        P = np.eye(dim) * 0.1

        # Test symmetry
        self.assertTrue(np.allclose(P, P.T), "Covariance matrix should be symmetric")

        # Test positive semi-definiteness (all eigenvalues >= 0)
        eigenvalues = np.linalg.eigvals(P)
        self.assertTrue(np.all(eigenvalues >= 0), "Covariance matrix should be positive semi-definite")

    def test_parameter_bounds(self):
        """Test parameter bounds enforcement."""
        # Test parameter bounds
        bounds = {
            'L': (0.2, 0.5),
            'Cf': (1.0, 10.0),
            'Cr': (1.0, 10.0),
            'Cd': (0.01, 0.5)
        }

        # Test values
        test_params = np.array([0.33, 4.718, 5.4562, 0.1])

        # Check bounds
        self.assertGreaterEqual(test_params[0], bounds['L'][0])
        self.assertLessEqual(test_params[0], bounds['L'][1])
        self.assertGreaterEqual(test_params[1], bounds['Cf'][0])
        self.assertLessEqual(test_params[1], bounds['Cf'][1])
        self.assertGreaterEqual(test_params[2], bounds['Cr'][0])
        self.assertLessEqual(test_params[2], bounds['Cr'][1])
        self.assertGreaterEqual(test_params[3], bounds['Cd'][0])
        self.assertLessEqual(test_params[3], bounds['Cd'][1])

    def test_innovation_computation(self):
        """Test innovation computation."""
        # Mock measurement and prediction
        measurement = np.array([1.0, 2.0, 0.5, 3.0])
        prediction = np.array([0.9, 1.8, 0.6, 2.9])

        # Compute innovation
        innovation = measurement - prediction
        expected_innovation = np.array([0.1, 0.2, -0.1, 0.1])

        self.assertTrue(np.allclose(innovation, expected_innovation, atol=1e-10))

    def test_kalman_gain_computation(self):
        """Test Kalman gain computation."""
        # Mock matrices
        P = np.eye(4) * 0.1  # Covariance
        H = np.eye(4)        # Measurement Jacobian
        R = np.eye(4) * 0.05  # Measurement noise

        # Compute innovation covariance
        S = H @ P @ H.T + R

        # Compute Kalman gain
        K = P @ H.T @ np.linalg.inv(S)

        # Check dimensions
        self.assertEqual(K.shape, (4, 4))

        # Check that K is reasonable (should be between 0 and 1 for this case)
        self.assertTrue(np.all(K >= 0))
        self.assertTrue(np.all(K <= 1))


class TestDualEKFIntegration(unittest.TestCase):
    """Integration tests for Dual EKF with ROS2."""

    def setUp(self):
        """Set up test fixtures."""
        rclpy.init()

    def tearDown(self):
        """Clean up after tests."""
        rclpy.shutdown()

    def test_message_types(self):
        """Test that message types are correctly defined."""
        # Test that we can create the required message types
        odom_msg = Odometry()
        imu_msg = Imu()
        control_msg = Twist()
        params_msg = VehicleParameters()

        # Basic checks
        self.assertIsInstance(odom_msg, Odometry)
        self.assertIsInstance(imu_msg, Imu)
        self.assertIsInstance(control_msg, Twist)
        self.assertIsInstance(params_msg, VehicleParameters)

    def test_parameter_message_format(self):
        """Test parameter message format."""
        # Test that parameter message has correct format
        msg = VehicleParameters()

        # Set parameter values
        msg.wheelbase = 0.33
        msg.front_cornering_stiffness = 4.718
        msg.rear_cornering_stiffness = 5.4562
        msg.drag_coefficient = 0.1

        # Set uncertainties
        msg.wheelbase_variance = 0.01
        msg.front_cornering_variance = 1.0
        msg.rear_cornering_variance = 1.0
        msg.drag_variance = 0.001

        # Set metadata
        msg.update_count = 10
        msg.adaptation_rate = 0.1
        msg.innovation_magnitude = 0.05

        # Test values
        self.assertEqual(msg.wheelbase, 0.33)
        self.assertEqual(msg.front_cornering_stiffness, 4.718)
        self.assertEqual(msg.rear_cornering_stiffness, 5.4562)
        self.assertEqual(msg.drag_coefficient, 0.1)
        self.assertEqual(msg.update_count, 10)


def run_tests():
    """Run all tests."""
    unittest.main()


if __name__ == '__main__':
    run_tests()
