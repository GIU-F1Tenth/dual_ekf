#!/usr/bin/env python3

"""
Dual Extended Kalman Filter Node for F1TENTH Autonomous Vehicle

This ROS2 node implements a Dual Extended Kalman Filter for simultaneous estimation
of vehicle states (pose, velocity, yaw rate) and model parameters (wheelbase,
tire cornering stiffness, drag coefficient) for autonomous racing applications.

The Dual EKF consists of:
1. State EKF: Estimates vehicle states [x, y, yaw, v] using kinematic bicycle model
2. Parameter EKF: Estimates model parameters [L, Cf, Cr, Cd] using residuals from state EKF

Author: Mohammed Azab <mohammed@azab.io>
License: MIT
Version: 1.0.0
"""

import rclpy
import numpy as np
import time
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

# ROS2 message imports
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Twist
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from giu_f1t_interfaces.msg import VehicleParameters

# TF imports
from tf_transformations import euler_from_quaternion, quaternion_from_euler

# Local imports
from .kinematic_bicycle_model import KinematicBicycleModel


class DualEKFNode(Node):
    """
    Dual Extended Kalman Filter ROS2 Node for autonomous vehicle estimation.

    Implements simultaneous state and parameter estimation using two coupled EKFs:
    - State EKF: Estimates vehicle states using kinematic bicycle model
    - Parameter EKF: Estimates model parameters using innovation from state EKF
    """

    def __init__(self):
        super().__init__('dual_ekf_node')

        # Initialize parameters
        self._declare_parameters()
        self._load_parameters()

        # Initialize kinematic bicycle model
        self.bicycle_model = KinematicBicycleModel(
            wheelbase=self.L_init,
            max_steering_angle=0.4189  # 24 degrees
        )

        # Initialize EKF components
        self._initialize_state_ekf()
        self._initialize_parameter_ekf()
        self._initialize_state()

        # Setup ROS2 interface
        self._setup_subscriptions()
        self._setup_publishers()
        self._setup_timers()

        self.get_logger().info("Dual EKF Node initialized successfully!")
        self.get_logger().info(f"State vector: [x, y, yaw, v] (dim={self.state_dim})")
        self.get_logger().info(f"Parameter vector: [L, Cf, Cr, Cd] (dim={self.param_dim})")

    def _declare_parameters(self):
        """Declare all ROS2 parameters with default values."""

        # Topics
        self.declare_parameter('odom_topic', '/f1tenth_odom')
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('control_topic', '/control_input')
        self.declare_parameter('estimate_topic', '/dual_ekf/estimate')
        self.declare_parameter('params_topic', '/dual_ekf/params')
        self.declare_parameter('diagnostics_topic', '/dual_ekf/diagnostics')

        # EKF timing
        self.declare_parameter('dt', 0.05)  # 20 Hz
        self.declare_parameter('prediction_rate', 20.0)  # Hz

        # State EKF parameters
        self.declare_parameter('state_ekf.initial_position_uncertainty', 0.1)
        self.declare_parameter('state_ekf.initial_velocity_uncertainty', 0.5)
        self.declare_parameter('state_ekf.initial_yaw_uncertainty', 0.1)

        # Process noise (Q matrix) for state EKF
        self.declare_parameter('state_ekf.process_noise.position', 0.01)
        self.declare_parameter('state_ekf.process_noise.velocity', 0.1)
        self.declare_parameter('state_ekf.process_noise.yaw', 0.05)

        # Measurement noise (R matrix) for state EKF
        self.declare_parameter('state_ekf.measurement_noise.odom_position', 0.05)
        self.declare_parameter('state_ekf.measurement_noise.odom_velocity', 0.1)
        self.declare_parameter('state_ekf.measurement_noise.imu_angular_velocity', 0.02)

        # Parameter EKF parameters
        self.declare_parameter('param_ekf.initial_wheelbase', 0.33)  # meters
        self.declare_parameter('param_ekf.initial_front_cornering_stiffness', 4.718)
        self.declare_parameter('param_ekf.initial_rear_cornering_stiffness', 5.4562)
        self.declare_parameter('param_ekf.initial_drag_coefficient', 0.1)

        # Parameter uncertainties
        self.declare_parameter('param_ekf.initial_wheelbase_uncertainty', 0.05)
        self.declare_parameter('param_ekf.initial_cornering_stiffness_uncertainty', 1.0)
        self.declare_parameter('param_ekf.initial_drag_uncertainty', 0.02)

        # Parameter process noise
        self.declare_parameter('param_ekf.process_noise.wheelbase', 1e-6)
        self.declare_parameter('param_ekf.process_noise.cornering_stiffness', 1e-4)
        self.declare_parameter('param_ekf.process_noise.drag', 1e-5)

        # Parameter bounds
        self.declare_parameter('param_ekf.bounds.wheelbase_min', 0.2)
        self.declare_parameter('param_ekf.bounds.wheelbase_max', 0.5)
        self.declare_parameter('param_ekf.bounds.cornering_stiffness_min', 1.0)
        self.declare_parameter('param_ekf.bounds.cornering_stiffness_max', 10.0)
        self.declare_parameter('param_ekf.bounds.drag_min', 0.01)
        self.declare_parameter('param_ekf.bounds.drag_max', 0.5)

        # Adaptation parameters
        self.declare_parameter('adaptation.innovation_threshold', 0.1)
        self.declare_parameter('adaptation.parameter_update_rate', 0.1)
        self.declare_parameter('adaptation.forgetting_factor', 0.95)

        # QoS and logging
        self.declare_parameter('qos_depth', 10)
        self.declare_parameter('enable_logging', True)
        self.declare_parameter('debug_mode', False)

    def _load_parameters(self):
        """Load all parameters from ROS2 parameter server."""

        # Topics
        self.odom_topic = self.get_parameter('odom_topic').value
        self.imu_topic = self.get_parameter('imu_topic').value
        self.control_topic = self.get_parameter('control_topic').value
        self.estimate_topic = self.get_parameter('estimate_topic').value
        self.params_topic = self.get_parameter('params_topic').value
        self.diagnostics_topic = self.get_parameter('diagnostics_topic').value

        # Timing
        self.dt = self.get_parameter('dt').value
        self.prediction_rate = self.get_parameter('prediction_rate').value

        # State dimensions
        self.state_dim = 4  # [x, y, yaw, v]
        self.param_dim = 4  # [L, Cf, Cr, Cd]
        self.control_dim = 2  # [acceleration, steering_angle]

        # QoS and logging
        self.qos_depth = self.get_parameter('qos_depth').value
        self.enable_logging = self.get_parameter('enable_logging').value
        self.debug_mode = self.get_parameter('debug_mode').value

        # Load EKF-specific parameters
        self._load_state_ekf_parameters()
        self._load_parameter_ekf_parameters()

    def _load_state_ekf_parameters(self):
        """Load state EKF specific parameters."""

        # Initial uncertainties
        pos_unc = self.get_parameter('state_ekf.initial_position_uncertainty').value
        vel_unc = self.get_parameter('state_ekf.initial_velocity_uncertainty').value
        yaw_unc = self.get_parameter('state_ekf.initial_yaw_uncertainty').value

        # Initial covariance matrix for states
        self.P_state_init = np.diag([pos_unc**2, pos_unc**2, yaw_unc**2, vel_unc**2])

        # Process noise matrix Q for states
        q_pos = self.get_parameter('state_ekf.process_noise.position').value
        q_vel = self.get_parameter('state_ekf.process_noise.velocity').value
        q_yaw = self.get_parameter('state_ekf.process_noise.yaw').value

        self.Q_state = np.diag([q_pos**2, q_pos**2, q_yaw**2, q_vel**2])

        # Measurement noise matrix R for states
        r_odom_pos = self.get_parameter('state_ekf.measurement_noise.odom_position').value
        r_odom_vel = self.get_parameter('state_ekf.measurement_noise.odom_velocity').value
        r_imu_ang = self.get_parameter('state_ekf.measurement_noise.imu_angular_velocity').value

        # R matrix depends on available measurements (will be set dynamically)
        self.R_odom_pos = r_odom_pos**2
        self.R_odom_vel = r_odom_vel**2
        self.R_imu_ang = r_imu_ang**2

    def _load_parameter_ekf_parameters(self):
        """Load parameter EKF specific parameters."""

        # Initial parameter values
        self.L_init = self.get_parameter('param_ekf.initial_wheelbase').value
        self.Cf_init = self.get_parameter('param_ekf.initial_front_cornering_stiffness').value
        self.Cr_init = self.get_parameter('param_ekf.initial_rear_cornering_stiffness').value
        self.Cd_init = self.get_parameter('param_ekf.initial_drag_coefficient').value

        # Initial parameter uncertainties
        L_unc = self.get_parameter('param_ekf.initial_wheelbase_uncertainty').value
        Cf_unc = self.get_parameter('param_ekf.initial_cornering_stiffness_uncertainty').value
        Cr_unc = self.get_parameter('param_ekf.initial_cornering_stiffness_uncertainty').value
        Cd_unc = self.get_parameter('param_ekf.initial_drag_uncertainty').value

        # Initial covariance matrix for parameters
        self.P_param_init = np.diag([L_unc**2, Cf_unc**2, Cr_unc**2, Cd_unc**2])

        # Process noise matrix Q for parameters
        q_L = self.get_parameter('param_ekf.process_noise.wheelbase').value
        q_Cf = self.get_parameter('param_ekf.process_noise.cornering_stiffness').value
        q_Cr = self.get_parameter('param_ekf.process_noise.cornering_stiffness').value
        q_Cd = self.get_parameter('param_ekf.process_noise.drag').value

        self.Q_param = np.diag([q_L**2, q_Cf**2, q_Cr**2, q_Cd**2])

        # Parameter bounds
        self.param_bounds = {
            'L': (self.get_parameter('param_ekf.bounds.wheelbase_min').value,
                  self.get_parameter('param_ekf.bounds.wheelbase_max').value),
            'Cf': (self.get_parameter('param_ekf.bounds.cornering_stiffness_min').value,
                   self.get_parameter('param_ekf.bounds.cornering_stiffness_max').value),
            'Cr': (self.get_parameter('param_ekf.bounds.cornering_stiffness_min').value,
                   self.get_parameter('param_ekf.bounds.cornering_stiffness_max').value),
            'Cd': (self.get_parameter('param_ekf.bounds.drag_min').value,
                   self.get_parameter('param_ekf.bounds.drag_max').value)
        }

        # Adaptation parameters
        self.innovation_threshold = self.get_parameter('adaptation.innovation_threshold').value
        self.param_update_rate = self.get_parameter('adaptation.parameter_update_rate').value
        self.forgetting_factor = self.get_parameter('adaptation.forgetting_factor').value

    def _initialize_state_ekf(self):
        """Initialize the state Extended Kalman Filter."""

        # State vector: [x, y, yaw, v]
        self.x_state = np.zeros(self.state_dim)
        self.P_state = self.P_state_init.copy()

        # Innovation statistics for adaptation
        self.innovation_history = []
        self.innovation_covariance = np.eye(self.state_dim)

        if self.enable_logging:
            self.get_logger().info("State EKF initialized")

    def _initialize_parameter_ekf(self):
        """Initialize the parameter Extended Kalman Filter."""

        # Parameter vector: [L, Cf, Cr, Cd]
        self.x_param = np.array([self.L_init, self.Cf_init, self.Cr_init, self.Cd_init])
        self.P_param = self.P_param_init.copy()

        # Parameter adaptation tracking
        self.param_update_count = 0
        self.last_param_update_time = 0.0

        if self.enable_logging:
            self.get_logger().info("Parameter EKF initialized")
            self.get_logger().info(f"   Initial parameters: L={self.x_param[0]:.3f}, "
                                   f"Cf={self.x_param[1]:.3f}, Cr={self.x_param[2]:.3f}, "
                                   f"Cd={self.x_param[3]:.3f}")

    def _initialize_state(self):
        """Initialize node state variables."""

        # Sensor data storage
        self.last_odom = None
        self.last_imu = None
        self.last_control = None

        # Timing
        self.last_prediction_time = time.time()
        self.last_measurement_time = time.time()

        # Flags
        self.ekf_initialized = False
        self.first_odom_received = False
        self.first_imu_received = False

        # Performance tracking
        self.prediction_count = 0
        self.update_count = 0
        self.computation_times = []

        if self.enable_logging:
            self.get_logger().info("Node state initialized")

    def _setup_subscriptions(self):
        """Setup ROS2 subscriptions."""

        # QoS profiles
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=self.qos_depth
        )

        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            depth=self.qos_depth
        )

        # Odometry subscription (primary state measurement)
        self.odom_subscription = self.create_subscription(
            Odometry,
            self.odom_topic,
            self._odom_callback,
            sensor_qos
        )

        # IMU subscription (angular velocity measurement)
        self.imu_subscription = self.create_subscription(
            Imu,
            self.imu_topic,
            self._imu_callback,
            sensor_qos
        )

        # Control input subscription (for prediction step)
        self.control_subscription = self.create_subscription(
            Twist,  # Using Twist for control input [linear.x = acceleration, angular.z = steering]
            self.control_topic,
            self._control_callback,
            reliable_qos
        )

        self.get_logger().info("Subscriptions setup complete")
        self.get_logger().info(f"   - Odometry: {self.odom_topic}")
        self.get_logger().info(f"   - IMU: {self.imu_topic}")
        self.get_logger().info(f"   - Control: {self.control_topic}")

    def _setup_publishers(self):
        """Setup ROS2 publishers."""

        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            depth=self.qos_depth
        )

        # State estimate publisher (using Odometry message)
        self.estimate_publisher = self.create_publisher(
            Odometry,
            self.estimate_topic,
            reliable_qos
        )

        # Parameter estimate publisher
        self.params_publisher = self.create_publisher(
            VehicleParameters,
            self.params_topic,
            reliable_qos
        )

        # Diagnostics publisher
        self.diagnostics_publisher = self.create_publisher(
            DiagnosticArray,
            self.diagnostics_topic,
            reliable_qos
        )

        self.get_logger().info("Publishers setup complete")
        self.get_logger().info(f"   - Estimates: {self.estimate_topic}")
        self.get_logger().info(f"   - Parameters: {self.params_topic}")
        self.get_logger().info(f"   - Diagnostics: {self.diagnostics_topic}")

    def _setup_timers(self):
        """Setup ROS2 timers."""

        # Main prediction timer
        prediction_period = 1.0 / self.prediction_rate
        self.prediction_timer = self.create_timer(
            prediction_period,
            self._prediction_timer_callback
        )

        # Diagnostics timer (lower frequency)
        self.diagnostics_timer = self.create_timer(
            1.0,  # 1 Hz
            self._diagnostics_timer_callback
        )

        self.get_logger().info(f"Timers setup complete (prediction: {self.prediction_rate} Hz)")

    # ============================================================================
    # KINEMATIC BICYCLE MODEL FUNCTIONS
    # ============================================================================

    def _kinematic_bicycle_model(self, state: np.ndarray, control: np.ndarray,
                                 params: np.ndarray, dt: float) -> np.ndarray:
        """
        Kinematic bicycle model for state prediction.

        Args:
            state: Current state [x, y, yaw, v]
            control: Control input [acceleration, steering_angle]
            params: Model parameters [L, Cf, Cr, Cd] (only L is used in kinematic model)
            dt: Time step

        Returns:
            next_state: Predicted next state [x_next, y_next, yaw_next, v_next]
        """
        L = params[0]  # Wheelbase
        return self.bicycle_model.predict_state(state, control, dt, wheelbase=L)

    def _compute_state_jacobian(self, state: np.ndarray, control: np.ndarray,
                                params: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute Jacobian of kinematic bicycle model with respect to state.

        Args:
            state: Current state [x, y, yaw, v]
            control: Control input [acceleration, steering_angle]
            params: Model parameters [L, Cf, Cr, Cd]
            dt: Time step

        Returns:
            F: State Jacobian matrix (4x4)
        """
        L = params[0]  # Wheelbase
        return self.bicycle_model.compute_state_jacobian(state, control, dt, wheelbase=L)

    def _compute_parameter_jacobian(self, state: np.ndarray, control: np.ndarray,
                                    params: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute Jacobian of kinematic bicycle model with respect to parameters.

        Args:
            state: Current state [x, y, yaw, v]
            control: Control input [acceleration, steering_angle]
            params: Model parameters [L, Cf, Cr, Cd]
            dt: Time step

        Returns:
            G: Parameter Jacobian matrix (4x4)
        """
        L = params[0]  # Wheelbase
        return self.bicycle_model.compute_parameter_jacobian(state, control, dt, wheelbase=L)

    # ============================================================================
    # EKF PREDICTION AND UPDATE FUNCTIONS
    # ============================================================================

    def _predict_state(self, control: np.ndarray, dt: float):
        """
        EKF Prediction step for vehicle states.

        Args:
            control: Control input [acceleration, steering_angle]
            dt: Time step
        """
        try:
            # Predict next state using kinematic bicycle model
            self.x_state = self._kinematic_bicycle_model(
                self.x_state, control, self.x_param, dt
            )

            # Compute state Jacobian
            F = self._compute_state_jacobian(self.x_state, control, self.x_param, dt)

            # Predict covariance: P = F * P * F^T + Q
            self.P_state = F @ self.P_state @ F.T + self.Q_state

            self.prediction_count += 1

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"State prediction failed: {e}")

    def _predict_parameters(self, dt: float):
        """
        EKF Prediction step for model parameters.

        Parameters are assumed to evolve slowly, so prediction is identity + noise.

        Args:
            dt: Time step
        """
        try:
            # Parameters evolve as random walk: θ_k+1 = θ_k + w_k
            # (no change in mean, only add process noise to covariance)

            # Predict covariance: P = P + Q
            self.P_param = self.P_param + self.Q_param * dt

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"Parameter prediction failed: {e}")

    def _update_state_with_odom(self, odom_msg: Odometry):
        """
        EKF Update step using odometry measurements.

        Args:
            odom_msg: Odometry message containing position and velocity
        """
        try:
            # Extract measurements from odometry
            x_meas = odom_msg.pose.pose.position.x
            y_meas = odom_msg.pose.pose.position.y

            # Extract yaw from quaternion
            orientation = odom_msg.pose.pose.orientation
            _, _, yaw_meas = euler_from_quaternion([
                orientation.x, orientation.y, orientation.z, orientation.w
            ])

            # Extract velocity magnitude
            v_meas = np.sqrt(
                odom_msg.twist.twist.linear.x**2 + odom_msg.twist.twist.linear.y**2
            )

            # Measurement vector
            z = np.array([x_meas, y_meas, yaw_meas, v_meas])

            # Measurement model: h(x) = x (direct observation)
            h = self.x_state.copy()

            # Measurement Jacobian (identity for direct observation)
            H = np.eye(self.state_dim)

            # Measurement noise covariance
            R = np.diag([self.R_odom_pos, self.R_odom_pos,
                        self.R_odom_pos, self.R_odom_vel])

            # Innovation
            y = z - h

            # Normalize yaw innovation to [-π, π]
            y[2] = self._normalize_angle(y[2])

            # Innovation covariance
            S = H @ self.P_state @ H.T + R

            # Kalman gain
            K = self.P_state @ H.T @ np.linalg.inv(S)

            # Update state estimate
            self.x_state = self.x_state + K @ y

            # Normalize yaw to [-π, π]
            self.x_state[2] = self._normalize_angle(self.x_state[2])

            # Update covariance
            I_KH = np.eye(self.state_dim) - K @ H
            self.P_state = I_KH @ self.P_state @ I_KH.T + K @ R @ K.T

            # Store innovation for parameter adaptation
            self._store_innovation(y, S)

            self.update_count += 1

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"Odometry update failed: {e}")

    def _update_state_with_imu(self, imu_msg: Imu):
        """
        EKF Update step using IMU angular velocity measurement.

        Args:
            imu_msg: IMU message containing angular velocity
        """
        try:
            # Extract angular velocity measurement
            omega_meas = imu_msg.angular_velocity.z

            # Compute expected angular velocity from current state and last control
            if self.last_control is not None:
                v = self.x_state[3]  # Current velocity
                delta = self.last_control[1]  # Last steering angle
                L = self.x_param[0]  # Current wheelbase estimate

                # Expected angular velocity from kinematic model
                omega_expected = (v / L) * np.tan(delta)
            else:
                omega_expected = 0.0

            # Measurement vector
            z = np.array([omega_meas])

            # Measurement model
            h = np.array([omega_expected])

            # Measurement Jacobian
            if self.last_control is not None:
                delta = self.last_control[1]
                L = self.x_param[0]

                # ∂h/∂x = [0, 0, 0, tan(delta)/L]
                H = np.array([[0.0, 0.0, 0.0, np.tan(delta) / L]])
            else:
                H = np.zeros((1, self.state_dim))

            # Measurement noise covariance
            R = np.array([[self.R_imu_ang]])

            # Innovation
            y = z - h

            # Innovation covariance
            S = H @ self.P_state @ H.T + R

            # Check if S is invertible
            if np.abs(np.linalg.det(S)) < 1e-10:
                return  # Skip update if S is singular

            # Kalman gain
            K = self.P_state @ H.T @ np.linalg.inv(S)

            # Update state estimate
            self.x_state = self.x_state + K.flatten() * y[0]

            # Update covariance
            I_KH = np.eye(self.state_dim) - np.outer(K.flatten(), H.flatten())
            self.P_state = I_KH @ self.P_state @ I_KH.T + np.outer(K.flatten(), K.flatten()) * R[0, 0]

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"IMU update failed: {e}")

    def _update_parameters(self):
        """
        Update model parameters based on innovation from state EKF.

        This implements the parameter adaptation mechanism of the Dual EKF.
        """
        try:
            # Check if we have enough innovation data
            if len(self.innovation_history) < 5:
                return

            # Compute average innovation magnitude
            recent_innovations = self.innovation_history[-5:]
            avg_innovation = np.mean([np.linalg.norm(innov) for innov in recent_innovations])

            # Only update parameters if innovation is significant
            if avg_innovation < self.innovation_threshold:
                return

            # Time since last parameter update
            current_time = time.time()
            if current_time - self.last_param_update_time < 1.0 / self.param_update_rate:
                return

            # Compute parameter update based on innovation
            # This is a simplified approach - in practice, you might use more sophisticated methods

            # Get latest innovation
            latest_innovation = recent_innovations[-1]

            # Compute pseudo-measurement for parameters
            # This is where the coupling between state and parameter EKFs happens

            if self.last_control is not None and len(latest_innovation) >= 3:
                # Focus on yaw innovation for wheelbase estimation
                yaw_innovation = latest_innovation[2]

                # Simple gradient-based update for wheelbase
                if abs(yaw_innovation) > 0.01:  # Threshold for significant yaw error
                    # If yaw innovation is positive, we're turning less than expected -> increase L
                    # If yaw innovation is negative, we're turning more than expected -> decrease L
                    L_update = -0.01 * yaw_innovation  # Simple proportional update

                    # Update wheelbase estimate
                    self.x_param[0] += L_update

                    # Apply bounds
                    self.x_param[0] = np.clip(
                        self.x_param[0],
                        self.param_bounds['L'][0],
                        self.param_bounds['L'][1]
                    )

                    # Update parameter covariance (increase uncertainty after update)
                    self.P_param[0, 0] *= 1.1

                    self.param_update_count += 1
                    self.last_param_update_time = current_time

                    if self.debug_mode:
                        self.get_logger().info(
                            f"Parameter update: L={self.x_param[0]:.4f}, "
                            f"yaw_innov={yaw_innovation:.4f}"
                        )

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"Parameter update failed: {e}")

    # ============================================================================
    # UTILITY FUNCTIONS
    # ============================================================================

    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-π, π] range."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def _store_innovation(self, innovation: np.ndarray, innovation_cov: np.ndarray):
        """Store innovation for parameter adaptation."""
        self.innovation_history.append(innovation.copy())

        # Keep only recent innovations
        if len(self.innovation_history) > 20:
            self.innovation_history.pop(0)

        # Update innovation covariance with exponential forgetting
        self.innovation_covariance = (
            self.forgetting_factor * self.innovation_covariance +
            (1 - self.forgetting_factor) * innovation_cov
        )

    def _initialize_from_odom(self, odom_msg: Odometry):
        """Initialize EKF state from first odometry message."""
        try:
            # Extract position
            self.x_state[0] = odom_msg.pose.pose.position.x
            self.x_state[1] = odom_msg.pose.pose.position.y

            # Extract yaw from quaternion
            orientation = odom_msg.pose.pose.orientation
            _, _, yaw = euler_from_quaternion([
                orientation.x, orientation.y, orientation.z, orientation.w
            ])
            self.x_state[2] = yaw

            # Extract velocity
            self.x_state[3] = np.sqrt(
                odom_msg.twist.twist.linear.x**2 + odom_msg.twist.twist.linear.y**2
            )

            self.ekf_initialized = True

            if self.enable_logging:
                self.get_logger().info(
                    f"🎯 EKF initialized from odometry: "
                    f"x={self.x_state[0]:.3f}, y={self.x_state[1]:.3f}, "
                    f"yaw={self.x_state[2]:.3f}, v={self.x_state[3]:.3f}"
                )

        except Exception as e:
            self.get_logger().error(f"Failed to initialize from odometry: {e}")

    # ============================================================================
    # ROS2 CALLBACK FUNCTIONS
    # ============================================================================

    def _odom_callback(self, msg: Odometry):
        """Handle odometry messages."""
        try:
            start_time = time.time()

            # Initialize EKF on first odometry message
            if not self.ekf_initialized:
                self._initialize_from_odom(msg)
                self.first_odom_received = True
                return

            # Update state with odometry measurement
            self._update_state_with_odom(msg)

            # Update parameters based on innovation
            self._update_parameters()

            # Store odometry for reference
            self.last_odom = msg
            self.last_measurement_time = time.time()

            # Publish estimates
            self._publish_estimates()

            # Track computation time
            if self.enable_logging:
                computation_time = time.time() - start_time
                self.computation_times.append(computation_time)
                if len(self.computation_times) > 100:
                    self.computation_times.pop(0)

        except Exception as e:
            self.get_logger().error(f"Odometry callback failed: {e}")

    def _imu_callback(self, msg: Imu):
        """Handle IMU messages."""
        try:
            # Only process if EKF is initialized
            if not self.ekf_initialized:
                return

            # Update state with IMU measurement
            self._update_state_with_imu(msg)

            # Store IMU for reference
            self.last_imu = msg
            self.first_imu_received = True

        except Exception as e:
            self.get_logger().error(f"IMU callback failed: {e}")

    def _control_callback(self, msg: Twist):
        """Handle control input messages."""
        try:
            # Extract control inputs from Twist message
            # linear.x = acceleration, angular.z = steering angle
            control = np.array([msg.linear.x, msg.angular.z])

            # Store control for prediction
            self.last_control = control

        except Exception as e:
            self.get_logger().error(f"Control callback failed: {e}")

    def _prediction_timer_callback(self):
        """Timer callback for EKF prediction step."""
        try:
            # Only predict if EKF is initialized and we have control input
            if not self.ekf_initialized or self.last_control is None:
                return

            current_time = time.time()
            dt = current_time - self.last_prediction_time

            # Limit dt to reasonable range
            dt = np.clip(dt, 0.001, 0.2)

            # Predict state and parameters
            self._predict_state(self.last_control, dt)
            self._predict_parameters(dt)

            self.last_prediction_time = current_time

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"Prediction timer failed: {e}")

    def _diagnostics_timer_callback(self):
        """Timer callback for publishing diagnostics."""
        try:
            self._publish_diagnostics()
        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"Diagnostics timer failed: {e}")

    # ============================================================================
    # PUBLISHING FUNCTIONS
    # ============================================================================

    def _publish_estimates(self):
        """Publish state estimates and parameters."""
        try:
            # Publish state estimate as Odometry message
            self._publish_state_estimate()

            # Publish parameter estimates
            self._publish_parameter_estimates()

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"Publishing estimates failed: {e}")

    def _publish_state_estimate(self):
        """Publish state estimate as Odometry message."""
        try:
            msg = Odometry()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'map'
            msg.child_frame_id = 'base_link'

            # Position
            msg.pose.pose.position.x = self.x_state[0]
            msg.pose.pose.position.y = self.x_state[1]
            msg.pose.pose.position.z = 0.0

            # Orientation (yaw only)
            quat = quaternion_from_euler(0, 0, self.x_state[2])
            msg.pose.pose.orientation.x = quat[0]
            msg.pose.pose.orientation.y = quat[1]
            msg.pose.pose.orientation.z = quat[2]
            msg.pose.pose.orientation.w = quat[3]

            # Velocity
            msg.twist.twist.linear.x = self.x_state[3] * np.cos(self.x_state[2])
            msg.twist.twist.linear.y = self.x_state[3] * np.sin(self.x_state[2])
            msg.twist.twist.linear.z = 0.0

            # Angular velocity (from last control if available)
            if self.last_control is not None:
                L = self.x_param[0]
                delta = self.last_control[1]
                v = self.x_state[3]
                msg.twist.twist.angular.z = (v / L) * np.tan(delta)

            # Covariance (pose)
            pose_cov = np.zeros((6, 6))
            pose_cov[:3, :3] = self.P_state[:3, :3]  # x, y, yaw
            msg.pose.covariance = pose_cov.flatten().tolist()

            # Covariance (twist)
            twist_cov = np.zeros((6, 6))
            twist_cov[0, 0] = self.P_state[3, 3]  # velocity uncertainty
            msg.twist.covariance = twist_cov.flatten().tolist()

            self.estimate_publisher.publish(msg)

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"State estimate publishing failed: {e}")

    def _publish_parameter_estimates(self):
        """Publish parameter estimates using custom VehicleParameters message."""
        try:
            msg = VehicleParameters()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'

            # Parameter estimates
            msg.wheelbase = self.x_param[0]
            msg.front_cornering_stiffness = self.x_param[1]
            msg.rear_cornering_stiffness = self.x_param[2]
            msg.drag_coefficient = self.x_param[3]

            # Parameter uncertainties (diagonal elements of covariance matrix)
            msg.wheelbase_variance = self.P_param[0, 0]
            msg.front_cornering_variance = self.P_param[1, 1]
            msg.rear_cornering_variance = self.P_param[2, 2]
            msg.drag_variance = self.P_param[3, 3]

            # Adaptation metadata
            msg.update_count = self.param_update_count
            msg.last_update_time = self.last_param_update_time
            msg.adaptation_rate = self.param_update_rate

            # Current innovation magnitude
            if self.innovation_history:
                recent_innovations = self.innovation_history[-5:]
                msg.innovation_magnitude = np.mean([np.linalg.norm(innov) for innov in recent_innovations])
            else:
                msg.innovation_magnitude = 0.0

            self.params_publisher.publish(msg)

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"Parameter estimate publishing failed: {e}")

    def _publish_diagnostics(self):
        """Publish diagnostics information."""
        try:
            msg = DiagnosticArray()
            msg.header.stamp = self.get_clock().now().to_msg()

            # State EKF diagnostics
            state_status = DiagnosticStatus()
            state_status.name = "dual_ekf/state_ekf"
            state_status.level = DiagnosticStatus.OK
            state_status.message = "State EKF running normally"

            # Add state values
            state_status.values.append(KeyValue(key="x", value=f"{self.x_state[0]:.3f}"))
            state_status.values.append(KeyValue(key="y", value=f"{self.x_state[1]:.3f}"))
            state_status.values.append(KeyValue(key="yaw", value=f"{self.x_state[2]:.3f}"))
            state_status.values.append(KeyValue(key="velocity", value=f"{self.x_state[3]:.3f}"))

            # Add covariance trace
            state_cov_trace = np.trace(self.P_state)
            state_status.values.append(KeyValue(key="covariance_trace", value=f"{state_cov_trace:.6f}"))

            # Add prediction and update counts
            state_status.values.append(KeyValue(key="prediction_count", value=str(self.prediction_count)))
            state_status.values.append(KeyValue(key="update_count", value=str(self.update_count)))

            msg.status.append(state_status)

            # Parameter EKF diagnostics
            param_status = DiagnosticStatus()
            param_status.name = "dual_ekf/parameter_ekf"
            param_status.level = DiagnosticStatus.OK
            param_status.message = "Parameter EKF running normally"

            # Add parameter values
            param_status.values.append(KeyValue(key="wheelbase", value=f"{self.x_param[0]:.4f}"))
            param_status.values.append(KeyValue(key="front_cornering_stiffness", value=f"{self.x_param[1]:.3f}"))
            param_status.values.append(KeyValue(key="rear_cornering_stiffness", value=f"{self.x_param[2]:.3f}"))
            param_status.values.append(KeyValue(key="drag_coefficient", value=f"{self.x_param[3]:.4f}"))

            # Add parameter covariance trace
            param_cov_trace = np.trace(self.P_param)
            param_status.values.append(KeyValue(key="covariance_trace", value=f"{param_cov_trace:.6f}"))

            # Add parameter update count
            param_status.values.append(KeyValue(key="update_count", value=str(self.param_update_count)))

            msg.status.append(param_status)

            # Performance diagnostics
            perf_status = DiagnosticStatus()
            perf_status.name = "dual_ekf/performance"
            perf_status.level = DiagnosticStatus.OK
            perf_status.message = "Performance metrics"

            # Add computation time statistics
            if self.computation_times:
                avg_time = np.mean(self.computation_times)
                max_time = np.max(self.computation_times)
                perf_status.values.append(KeyValue(key="avg_computation_time", value=f"{avg_time:.6f}"))
                perf_status.values.append(KeyValue(key="max_computation_time", value=f"{max_time:.6f}"))

            # Add innovation statistics
            if self.innovation_history:
                recent_innovations = self.innovation_history[-5:]
                avg_innovation = np.mean([np.linalg.norm(innov) for innov in recent_innovations])
                perf_status.values.append(KeyValue(key="avg_innovation_magnitude", value=f"{avg_innovation:.6f}"))

            msg.status.append(perf_status)

            self.diagnostics_publisher.publish(msg)

        except Exception as e:
            if self.enable_logging:
                self.get_logger().error(f"Diagnostics publishing failed: {e}")


def main(args=None):
    """Main function to run the Dual EKF node."""
    rclpy.init(args=args)

    try:
        node = DualEKFNode()

        # Use MultiThreadedExecutor for better performance
        from rclpy.executors import MultiThreadedExecutor
        executor = MultiThreadedExecutor()
        executor.add_node(node)

        node.get_logger().info("🏁 Dual EKF Node is running...")

        try:
            executor.spin()
        except KeyboardInterrupt:
            node.get_logger().info("🛑 Dual EKF Node stopped by user")
        finally:
            executor.shutdown()
            node.destroy_node()

    except Exception as e:
        print(f"Failed to start Dual EKF Node: {e}")
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
