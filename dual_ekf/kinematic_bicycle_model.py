#!/usr/bin/env python3

"""
Kinematic Bicycle Model for F1TENTH Vehicle Dynamics

This module implements the kinematic bicycle model for autonomous vehicle
simulation and control. The model provides state prediction and Jacobian
computation for Extended Kalman Filter applications.

Mathematical Model:
    State: [x, y, yaw, v]
    Control: [acceleration, steering_angle]
    Parameters: [wheelbase, front_cornering_stiffness, rear_cornering_stiffness, drag_coefficient]

State Equations:
    ẋ = v * cos(yaw)
    ẏ = v * sin(yaw)
    yaẇ = (v / L) * tan(δ)
    v̇ = a

Where:
    - (x, y): Position coordinates [m]
    - yaw: Heading angle [rad]
    - v: Forward velocity [m/s]
    - a: Acceleration [m/s²]
    - δ: Steering angle [rad]
    - L: Wheelbase [m]

Author: Mohammed Azab <mohammed@azab.io>
License: MIT
Version: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional
import warnings


class KinematicBicycleModel:
    """
    Kinematic bicycle model for vehicle dynamics simulation.
    
    This class implements the kinematic bicycle model commonly used in
    autonomous vehicle applications. It provides methods for state prediction,
    Jacobian computation, and model validation.
    """

    def __init__(self, wheelbase: float = 0.33, max_steering_angle: float = 0.4189):
        """
        Initialize the kinematic bicycle model.
        
        Args:
            wheelbase: Distance between front and rear axles [m]
            max_steering_angle: Maximum steering angle [rad] (default: 24 degrees)
        """
        self.wheelbase = wheelbase
        self.max_steering_angle = max_steering_angle
        
        # Model constraints
        self.max_velocity = 20.0  # m/s
        self.max_acceleration = 10.0  # m/s²
        
    def predict_state(self, state: np.ndarray, control: np.ndarray, 
                     dt: float, wheelbase: Optional[float] = None) -> np.ndarray:
        """
        Predict the next state using the kinematic bicycle model.
        
        Args:
            state: Current state [x, y, yaw, v]
            control: Control input [acceleration, steering_angle]
            dt: Time step [s]
            wheelbase: Optional wheelbase override [m]
            
        Returns:
            next_state: Predicted next state [x_next, y_next, yaw_next, v_next]
            
        Raises:
            ValueError: If input dimensions are incorrect
        """
        if len(state) != 4:
            raise ValueError(f"State must have 4 elements, got {len(state)}")
        if len(control) != 2:
            raise ValueError(f"Control must have 2 elements, got {len(control)}")
        if dt <= 0:
            raise ValueError(f"Time step must be positive, got {dt}")
            
        # Extract state variables
        x, y, yaw, v = state
        a, delta = control
        
        # Use provided wheelbase or default
        L = wheelbase if wheelbase is not None else self.wheelbase
        
        # Apply constraints
        delta = np.clip(delta, -self.max_steering_angle, self.max_steering_angle)
        a = np.clip(a, -self.max_acceleration, self.max_acceleration)
        
        # Compute state derivatives
        x_dot = v * np.cos(yaw)
        y_dot = v * np.sin(yaw)
        yaw_dot = (v / L) * np.tan(delta)
        v_dot = a
        
        # Euler integration
        x_next = x + dt * x_dot
        y_next = y + dt * y_dot
        yaw_next = yaw + dt * yaw_dot
        v_next = v + dt * v_dot
        
        # Apply velocity constraints
        v_next = np.clip(v_next, 0.0, self.max_velocity)
        
        # Normalize yaw angle to [-π, π]
        yaw_next = self._normalize_angle(yaw_next)
        
        return np.array([x_next, y_next, yaw_next, v_next])
    
    def compute_state_jacobian(self, state: np.ndarray, control: np.ndarray, 
                              dt: float, wheelbase: Optional[float] = None) -> np.ndarray:
        """
        Compute the Jacobian of the kinematic bicycle model with respect to state.
        
        Args:
            state: Current state [x, y, yaw, v]
            control: Control input [acceleration, steering_angle]
            dt: Time step [s]
            wheelbase: Optional wheelbase override [m]
            
        Returns:
            F: State Jacobian matrix (4x4)
            
        Mathematical Form:
            F = ∂f/∂x where f is the state transition function
        """
        if len(state) != 4:
            raise ValueError(f"State must have 4 elements, got {len(state)}")
        if len(control) != 2:
            raise ValueError(f"Control must have 2 elements, got {len(control)}")
            
        # Extract state variables
        x, y, yaw, v = state
        a, delta = control
        
        # Use provided wheelbase or default
        L = wheelbase if wheelbase is not None else self.wheelbase
        
        # Apply constraints to control inputs
        delta = np.clip(delta, -self.max_steering_angle, self.max_steering_angle)
        
        # Compute Jacobian matrix F = ∂f/∂x
        F = np.array([
            [1.0, 0.0, -dt * v * np.sin(yaw), dt * np.cos(yaw)],
            [0.0, 1.0, dt * v * np.cos(yaw), dt * np.sin(yaw)],
            [0.0, 0.0, 1.0, dt * np.tan(delta) / L],
            [0.0, 0.0, 0.0, 1.0]
        ])
        
        return F
    
    def compute_parameter_jacobian(self, state: np.ndarray, control: np.ndarray, 
                                  dt: float, wheelbase: Optional[float] = None) -> np.ndarray:
        """
        Compute the Jacobian of the kinematic bicycle model with respect to parameters.
        
        Args:
            state: Current state [x, y, yaw, v]
            control: Control input [acceleration, steering_angle]
            dt: Time step [s]
            wheelbase: Optional wheelbase override [m]
            
        Returns:
            G: Parameter Jacobian matrix (4x4)
            
        Note:
            For kinematic model, only wheelbase affects the dynamics.
            Other parameters (Cf, Cr, Cd) are included for future dynamic model extension.
        """
        if len(state) != 4:
            raise ValueError(f"State must have 4 elements, got {len(state)}")
        if len(control) != 2:
            raise ValueError(f"Control must have 2 elements, got {len(control)}")
            
        # Extract state variables
        x, y, yaw, v = state
        a, delta = control
        
        # Use provided wheelbase or default
        L = wheelbase if wheelbase is not None else self.wheelbase
        
        # Apply constraints to control inputs
        delta = np.clip(delta, -self.max_steering_angle, self.max_steering_angle)
        
        # Jacobian matrix G = ∂f/∂θ where θ = [L, Cf, Cr, Cd]
        G = np.zeros((4, 4))
        
        # Only wheelbase (L) affects the kinematic model
        # ∂yaw_next/∂L = -dt * v * tan(delta) / L²
        if L != 0:
            G[2, 0] = -dt * v * np.tan(delta) / (L**2)
        
        # Cf, Cr, Cd don't affect kinematic model (columns 1, 2, 3 remain zero)
        # These are reserved for future dynamic model extensions
        
        return G
    
    def compute_control_jacobian(self, state: np.ndarray, control: np.ndarray, 
                                dt: float, wheelbase: Optional[float] = None) -> np.ndarray:
        """
        Compute the Jacobian of the kinematic bicycle model with respect to control inputs.
        
        Args:
            state: Current state [x, y, yaw, v]
            control: Control input [acceleration, steering_angle]
            dt: Time step [s]
            wheelbase: Optional wheelbase override [m]
            
        Returns:
            B: Control Jacobian matrix (4x2)
        """
        if len(state) != 4:
            raise ValueError(f"State must have 4 elements, got {len(state)}")
        if len(control) != 2:
            raise ValueError(f"Control must have 2 elements, got {len(control)}")
            
        # Extract state variables
        x, y, yaw, v = state
        a, delta = control
        
        # Use provided wheelbase or default
        L = wheelbase if wheelbase is not None else self.wheelbase
        
        # Apply constraints to control inputs
        delta = np.clip(delta, -self.max_steering_angle, self.max_steering_angle)
        
        # Jacobian matrix B = ∂f/∂u where u = [acceleration, steering_angle]
        B = np.array([
            [0.0, 0.0],  # ∂x_next/∂[a, δ]
            [0.0, 0.0],  # ∂y_next/∂[a, δ]
            [0.0, dt * v / (L * np.cos(delta)**2)],  # ∂yaw_next/∂[a, δ]
            [dt, 0.0]    # ∂v_next/∂[a, δ]
        ])
        
        return B
    
    def validate_state(self, state: np.ndarray) -> bool:
        """
        Validate if the state is physically reasonable.
        
        Args:
            state: State vector [x, y, yaw, v]
            
        Returns:
            bool: True if state is valid, False otherwise
        """
        if len(state) != 4:
            return False
            
        x, y, yaw, v = state
        
        # Check for NaN or infinite values
        if not np.all(np.isfinite(state)):
            return False
            
        # Check velocity bounds
        if v < 0 or v > self.max_velocity:
            return False
            
        # Check yaw angle bounds (should be normalized)
        if abs(yaw) > 2 * np.pi:
            warnings.warn(f"Yaw angle {yaw} is not normalized")
            
        return True
    
    def validate_control(self, control: np.ndarray) -> bool:
        """
        Validate if the control input is physically reasonable.
        
        Args:
            control: Control vector [acceleration, steering_angle]
            
        Returns:
            bool: True if control is valid, False otherwise
        """
        if len(control) != 2:
            return False
            
        a, delta = control
        
        # Check for NaN or infinite values
        if not np.all(np.isfinite(control)):
            return False
            
        # Check acceleration bounds
        if abs(a) > self.max_acceleration:
            return False
            
        # Check steering angle bounds
        if abs(delta) > self.max_steering_angle:
            return False
            
        return True
    
    def _normalize_angle(self, angle: float) -> float:
        """
        Normalize angle to [-π, π] range.
        
        Args:
            angle: Angle in radians
            
        Returns:
            float: Normalized angle in [-π, π]
        """
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def get_model_info(self) -> dict:
        """
        Get information about the model configuration.
        
        Returns:
            dict: Model configuration parameters
        """
        return {
            'model_type': 'kinematic_bicycle',
            'wheelbase': self.wheelbase,
            'max_steering_angle': self.max_steering_angle,
            'max_velocity': self.max_velocity,
            'max_acceleration': self.max_acceleration,
            'state_dim': 4,
            'control_dim': 2,
            'parameter_dim': 4  # [L, Cf, Cr, Cd] for future extension
        }
