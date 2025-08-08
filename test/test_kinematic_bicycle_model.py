#!/usr/bin/env python3

"""
Test file for Kinematic Bicycle Model

Unit tests for the kinematic bicycle model implementation.

Author: Mohammed Azab <mohammed@azab.io>
License: MIT
"""

from dual_ekf.kinematic_bicycle_model import KinematicBicycleModel
import unittest
import numpy as np
import sys
import os

# Add the dual_ekf package to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


class TestKinematicBicycleModel(unittest.TestCase):
    """Test cases for kinematic bicycle model functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.model = KinematicBicycleModel(wheelbase=0.33, max_steering_angle=0.4189)

    def test_initialization(self):
        """Test model initialization."""
        self.assertEqual(self.model.wheelbase, 0.33)
        self.assertEqual(self.model.max_steering_angle, 0.4189)
        self.assertEqual(self.model.max_velocity, 20.0)
        self.assertEqual(self.model.max_acceleration, 10.0)

    def test_predict_state_straight_line(self):
        """Test state prediction for straight line motion."""
        # Initial state: at origin, facing forward, 1 m/s velocity
        state = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, yaw, v]
        control = np.array([0.0, 0.0])  # [acceleration, steering_angle]
        dt = 0.1

        next_state = self.model.predict_state(state, control, dt)

        # Expected: move 0.1m forward in x direction
        expected = np.array([0.1, 0.0, 0.0, 1.0])
        np.testing.assert_array_almost_equal(next_state, expected, decimal=6)

    def test_predict_state_acceleration(self):
        """Test state prediction with acceleration."""
        state = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, yaw, v]
        control = np.array([2.0, 0.0])  # [acceleration=2 m/s², steering=0]
        dt = 0.1

        next_state = self.model.predict_state(state, control, dt)

        # Expected: x = v*dt = 1*0.1 = 0.1, v = v + a*dt = 1 + 2*0.1 = 1.2
        expected = np.array([0.1, 0.0, 0.0, 1.2])
        np.testing.assert_array_almost_equal(next_state, expected, decimal=6)

    def test_predict_state_turning(self):
        """Test state prediction with turning."""
        state = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, yaw, v]
        control = np.array([0.0, 0.1])  # [acceleration=0, steering=0.1 rad]
        dt = 0.1

        next_state = self.model.predict_state(state, control, dt)

        # Expected yaw rate: (v/L) * tan(delta) = (1/0.33) * tan(0.1) ≈ 0.3027
        expected_yaw_dot = (1.0 / 0.33) * np.tan(0.1)
        expected_yaw = 0.0 + expected_yaw_dot * dt

        self.assertAlmostEqual(next_state[2], expected_yaw, places=4)
        self.assertAlmostEqual(next_state[3], 1.0, places=6)  # velocity unchanged

    def test_compute_state_jacobian(self):
        """Test state Jacobian computation."""
        state = np.array([1.0, 2.0, 0.5, 3.0])  # [x, y, yaw, v]
        control = np.array([1.0, 0.1])  # [acceleration, steering_angle]
        dt = 0.05

        F = self.model.compute_state_jacobian(state, control, dt)

        # Check dimensions
        self.assertEqual(F.shape, (4, 4))

        # Check diagonal elements (should be 1.0 for position states)
        self.assertEqual(F[0, 0], 1.0)
        self.assertEqual(F[1, 1], 1.0)
        self.assertEqual(F[2, 2], 1.0)
        self.assertEqual(F[3, 3], 1.0)

        # Check velocity coupling terms
        yaw = state[2]
        v = state[3]
        self.assertAlmostEqual(F[0, 2], -dt * v * np.sin(yaw), places=6)
        self.assertAlmostEqual(F[0, 3], dt * np.cos(yaw), places=6)
        self.assertAlmostEqual(F[1, 2], dt * v * np.cos(yaw), places=6)
        self.assertAlmostEqual(F[1, 3], dt * np.sin(yaw), places=6)

    def test_compute_parameter_jacobian(self):
        """Test parameter Jacobian computation."""
        state = np.array([1.0, 2.0, 0.5, 3.0])  # [x, y, yaw, v]
        control = np.array([1.0, 0.1])  # [acceleration, steering_angle]
        dt = 0.05

        G = self.model.compute_parameter_jacobian(state, control, dt)

        # Check dimensions
        self.assertEqual(G.shape, (4, 4))

        # Only wheelbase should affect the model (column 0)
        # Other parameters (Cf, Cr, Cd) should have zero effect in kinematic model
        self.assertTrue(np.all(G[:, 1] == 0))  # Cf column
        self.assertTrue(np.all(G[:, 2] == 0))  # Cr column
        self.assertTrue(np.all(G[:, 3] == 0))  # Cd column

        # Check wheelbase effect on yaw rate
        v = state[3]
        delta = control[1]
        L = 0.33
        expected_dYaw_dL = -dt * v * np.tan(delta) / (L**2)
        self.assertAlmostEqual(G[2, 0], expected_dYaw_dL, places=6)

    def test_validate_state(self):
        """Test state validation."""
        # Valid state
        valid_state = np.array([1.0, 2.0, 0.5, 3.0])
        self.assertTrue(self.model.validate_state(valid_state))

        # Invalid state - wrong dimension
        invalid_state = np.array([1.0, 2.0, 0.5])
        self.assertFalse(self.model.validate_state(invalid_state))

        # Invalid state - negative velocity
        invalid_state = np.array([1.0, 2.0, 0.5, -1.0])
        self.assertFalse(self.model.validate_state(invalid_state))

        # Invalid state - NaN
        invalid_state = np.array([1.0, 2.0, np.nan, 3.0])
        self.assertFalse(self.model.validate_state(invalid_state))

    def test_validate_control(self):
        """Test control validation."""
        # Valid control
        valid_control = np.array([2.0, 0.1])
        self.assertTrue(self.model.validate_control(valid_control))

        # Invalid control - wrong dimension
        invalid_control = np.array([2.0])
        self.assertFalse(self.model.validate_control(invalid_control))

        # Invalid control - excessive acceleration
        invalid_control = np.array([15.0, 0.1])
        self.assertFalse(self.model.validate_control(invalid_control))

        # Invalid control - excessive steering
        invalid_control = np.array([2.0, 1.0])
        self.assertFalse(self.model.validate_control(invalid_control))

    def test_angle_normalization(self):
        """Test angle normalization."""
        # Test various angles
        test_cases = [
            (0.0, 0.0),
            (np.pi, np.pi),
            (-np.pi, -np.pi),
            (2 * np.pi, 0.0),
            (-2 * np.pi, 0.0),
            (3 * np.pi, np.pi),  # 3π normalizes to π (equivalent to -π)
            (-3 * np.pi, -np.pi),  # -3π normalizes to -π (equivalent to π)
        ]

        for input_angle, expected in test_cases:
            normalized = self.model._normalize_angle(input_angle)
            self.assertAlmostEqual(normalized, expected, places=6)

        # Test that normalized angles are within [-π, π]
        test_angles = [5 * np.pi, -5 * np.pi, 10 * np.pi, -10 * np.pi]
        for angle in test_angles:
            normalized = self.model._normalize_angle(angle)
            self.assertGreaterEqual(normalized, -np.pi)
            self.assertLessEqual(normalized, np.pi)

    def test_constraints_applied(self):
        """Test that constraints are properly applied."""
        state = np.array([0.0, 0.0, 0.0, 1.0])

        # Test steering angle constraint
        excessive_steering = np.array([0.0, 1.0])  # 1 rad > max_steering_angle
        next_state = self.model.predict_state(state, excessive_steering, 0.1)

        # Should be limited to max_steering_angle
        expected_yaw_dot = (1.0 / 0.33) * np.tan(self.model.max_steering_angle)
        expected_yaw = expected_yaw_dot * 0.1
        self.assertAlmostEqual(next_state[2], expected_yaw, places=4)

        # Test acceleration constraint
        excessive_acceleration = np.array([15.0, 0.0])  # 15 m/s² > max_acceleration
        next_state = self.model.predict_state(state, excessive_acceleration, 0.1)

        # Should be limited to max_acceleration
        expected_velocity = 1.0 + self.model.max_acceleration * 0.1
        self.assertAlmostEqual(next_state[3], expected_velocity, places=6)

    def test_get_model_info(self):
        """Test model information retrieval."""
        info = self.model.get_model_info()

        self.assertEqual(info['model_type'], 'kinematic_bicycle')
        self.assertEqual(info['wheelbase'], 0.33)
        self.assertEqual(info['max_steering_angle'], 0.4189)
        self.assertEqual(info['state_dim'], 4)
        self.assertEqual(info['control_dim'], 2)
        self.assertEqual(info['parameter_dim'], 4)


def run_tests():
    """Run all tests."""
    unittest.main()


if __name__ == '__main__':
    run_tests()
