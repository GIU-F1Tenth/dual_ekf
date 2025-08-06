# Dual Extended Kalman Filter for F1TENTH Autonomous Racing

A ROS2 implementation of a Dual Extended Kalman Filter for simultaneous estimation of vehicle states and model parameters in autonomous racing applications.

## Overview

The Dual EKF consists of two coupled Extended Kalman Filters:

1. **State EKF**: Estimates vehicle states `[x, y, yaw, v]` using a kinematic bicycle model
2. **Parameter EKF**: Estimates model parameters `[L, Cf, Cr, Cd]` using innovation from the state EKF

This approach enables real-time adaptation to changing vehicle characteristics and improved state estimation accuracy.

## Features

- 🚗 **Modular Kinematic Bicycle Model**: Separate, reusable vehicle dynamics implementation
- 🔄 **Dual EKF Architecture**: Simultaneous state and parameter estimation
- 📊 **Real-time Adaptation**: Parameters adapt based on innovation feedback
- 🎛️ **Configurable Parameters**: Extensive tuning options via YAML files
- 📈 **Comprehensive Diagnostics**: Performance monitoring and debugging
- 🔌 **ROS2 Integration**: Standard message types and topic interfaces
- 🧪 **Comprehensive Testing**: Unit tests for all components
- 📚 **Example Scripts**: Demonstration of kinematic model usage

## Mathematical Model

### State Vector
```
x_state = [x, y, yaw, v]ᵀ
```
- `x, y`: Position coordinates (m)
- `yaw`: Heading angle (rad)
- `v`: Forward velocity (m/s)

### Parameter Vector
```
x_param = [L, Cf, Cr, Cd]ᵀ
```
- `L`: Wheelbase (m)
- `Cf`: Front cornering stiffness (N/rad)
- `Cr`: Rear cornering stiffness (N/rad)
- `Cd`: Drag coefficient (-)

### Kinematic Bicycle Model
```
ẋ = v * cos(yaw)
ẏ = v * sin(yaw)
yaẇ = (v / L) * tan(δ)
v̇ = a
```

Where:
- `a`: Acceleration (m/s²)
- `δ`: Steering angle (rad)

## Kinematic Bicycle Model

The kinematic bicycle model is implemented as a separate, reusable class (`KinematicBicycleModel`) that can be used independently of the Dual EKF:

### Features
- **State Prediction**: Forward simulation of vehicle dynamics
- **Jacobian Computation**: Analytical derivatives for EKF applications
- **Input Validation**: Checks for physically reasonable states and controls
- **Constraint Enforcement**: Automatic limiting of steering angles and accelerations
- **Angle Normalization**: Proper handling of angular states

### Usage Example
```python
from dual_ekf.kinematic_bicycle_model import KinematicBicycleModel

# Initialize model
model = KinematicBicycleModel(wheelbase=0.33, max_steering_angle=0.4189)

# Predict next state
state = np.array([0.0, 0.0, 0.0, 5.0])  # [x, y, yaw, v]
control = np.array([1.0, 0.1])  # [acceleration, steering_angle]
next_state = model.predict_state(state, control, dt=0.1)

# Compute Jacobians
F = model.compute_state_jacobian(state, control, dt=0.1)
G = model.compute_parameter_jacobian(state, control, dt=0.1)
```

### Running Examples
```bash
# Run kinematic bicycle model examples
python3 src/race_stack/dual_ekf/examples/kinematic_bicycle_example.py
```

## Installation

1. **Clone the package** into your ROS2 workspace:
```bash
cd ~/ws/src/race_stack
# Package is already included in the race_stack
```

2. **Install dependencies**:
```bash
cd ~/ws
rosdep install --from-paths src --ignore-src -r -y
```

3. **Build the package**:
```bash
cd ~/ws
colcon build --packages-select dual_ekf
source install/setup.bash
```

## Usage

### Basic Launch

```bash
# Launch with default parameters
ros2 launch dual_ekf dual_ekf.launch.py

# Launch with conservative parameters (recommended for initial testing)
ros2 launch dual_ekf dual_ekf_simple.launch.py

# Launch with custom configuration
ros2 launch dual_ekf dual_ekf.launch.py config:=dual_ekf_conservative

# Launch with debug mode enabled
ros2 launch dual_ekf dual_ekf.launch.py debug:=true
```

### Configuration-Based Launch

All parameters and topics are now configured through YAML files:

```bash
# Use default configuration (dual_ekf_params.yaml)
ros2 launch dual_ekf dual_ekf.launch.py

# Use conservative configuration (dual_ekf_conservative.yaml)
ros2 launch dual_ekf dual_ekf.launch.py config:=dual_ekf_conservative

# Create custom configuration and use it
ros2 launch dual_ekf dual_ekf.launch.py config:=my_custom_config
```

### Integration with Controllers

The Dual EKF is designed to replace direct odometry usage in controllers:

```bash
# Instead of controllers subscribing to /car_state/odom
# They should subscribe to /dual_ekf/estimate

# Example: Launch MPC with Dual EKF
ros2 launch dual_ekf dual_ekf_simple.launch.py &
ros2 launch mpc_controller mpc_controller.launch.py odom_topic:=/dual_ekf/estimate
```

## Topics

### Subscribed Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/f1tenth_odom` | `nav_msgs/Odometry` | Raw odometry from simulator |
| `/imu` | `sensor_msgs/Imu` | IMU angular velocity |
| `/control_input` | `geometry_msgs/Twist` | Control inputs (acceleration, steering) |

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/dual_ekf/estimate` | `nav_msgs/Odometry` | Estimated vehicle state |
| `/dual_ekf/params` | `giu_f1t_interfaces/VehicleParameters` | Estimated parameters with uncertainties |
| `/dual_ekf/diagnostics` | `diagnostic_msgs/DiagnosticArray` | Performance diagnostics |

### Custom Message: VehicleParameters

The `giu_f1t_interfaces/VehicleParameters` message provides comprehensive parameter estimates:

```msg
std_msgs/Header header

# Parameter estimates
float64 wheelbase                    # [m]
float64 front_cornering_stiffness    # [N/rad]
float64 rear_cornering_stiffness     # [N/rad]
float64 drag_coefficient             # [-]

# Uncertainties (variances)
float64 wheelbase_variance           # [m²]
float64 front_cornering_variance     # [N²/rad²]
float64 rear_cornering_variance      # [N²/rad²]
float64 drag_variance               # [-]

# Adaptation metadata
uint32 update_count                 # Number of updates
float64 last_update_time            # [s]
float64 adaptation_rate             # [Hz]
float64 innovation_magnitude        # Current innovation
```

## Configuration

All parameters and topics are configured through YAML files, making the launch files simple and clean.

### Parameter Files

- `config/dual_ekf_params.yaml`: Default configuration with standard F1TENTH topics
- `config/dual_ekf_conservative.yaml`: Conservative settings for initial testing

### Topic Configuration

Topics are configured in the YAML files under the `ros__parameters` section:

```yaml
dual_ekf_node:
  ros__parameters:
    # Input topics
    odom_topic: "/car_state/odom"
    imu_topic: "/vesc/sensors/imu/raw"
    control_topic: "/drive"

    # Output topics
    estimate_topic: "/dual_ekf/estimate"
    params_topic: "/dual_ekf/params"
    diagnostics_topic: "/dual_ekf/diagnostics"
```

### Key Parameters

#### State EKF
```yaml
state_ekf:
  initial_position_uncertainty: 0.1    # Initial position uncertainty (m)
  initial_velocity_uncertainty: 0.5    # Initial velocity uncertainty (m/s)
  process_noise:
    position: 0.01                     # Position process noise
    velocity: 0.1                      # Velocity process noise
    yaw: 0.05                         # Yaw process noise
```

#### Parameter EKF
```yaml
param_ekf:
  initial_wheelbase: 0.33              # Initial wheelbase estimate (m)
  process_noise:
    wheelbase: 1.0e-6                  # Wheelbase process noise
    cornering_stiffness: 1.0e-4        # Cornering stiffness process noise
```

#### Adaptation
```yaml
adaptation:
  innovation_threshold: 0.1            # Minimum innovation for parameter update
  parameter_update_rate: 0.1           # Maximum parameter updates per second
  forgetting_factor: 0.95              # Innovation covariance forgetting factor
```

## Monitoring and Debugging

### Real-time Monitoring

```bash
# Monitor state estimates
ros2 topic echo /dual_ekf/estimate

# Monitor parameter estimates (raw)
ros2 topic echo /dual_ekf/params

# Monitor parameter estimates (formatted display)
ros2 run dual_ekf parameter_monitor

# Monitor diagnostics
ros2 topic echo /dual_ekf/diagnostics
```

### Debug Mode

Enable debug mode for detailed logging:
```bash
ros2 launch dual_ekf dual_ekf_simple.launch.py debug_mode:=true
```

## Performance Tuning

### Conservative Settings (Recommended Start)
- Higher process noise for robustness
- Slower parameter adaptation
- Tighter parameter bounds

### Aggressive Settings (After Tuning)
- Lower process noise for precision
- Faster parameter adaptation
- Wider parameter bounds

### Tuning Guidelines

1. **Start Conservative**: Use `dual_ekf_conservative.yaml`
2. **Monitor Innovation**: Check `/dual_ekf/diagnostics` for innovation magnitude
3. **Adjust Process Noise**: Increase if estimates are too smooth, decrease if too noisy
4. **Tune Adaptation Rate**: Increase if parameters need faster adaptation
5. **Validate Performance**: Compare with ground truth or other estimators

## Integration with F1TENTH Stack

The Dual EKF is designed to integrate seamlessly with the existing F1TENTH autonomous racing stack:

### With MPC Controller
```bash
# Launch Dual EKF
ros2 launch dual_ekf dual_ekf_simple.launch.py

# Launch MPC with EKF estimates
ros2 launch mpc_controller mpc_controller.launch.py \
    odom_topic:=/dual_ekf/estimate
```

### With LQR Controller
```bash
# Launch Dual EKF
ros2 launch dual_ekf dual_ekf_simple.launch.py

# Launch LQR with EKF estimates
ros2 launch lqg_controller lqr_controller.launch.py \
    odom_topic:=/dual_ekf/estimate
```

## Testing

The package includes comprehensive unit tests for both the Dual EKF and the kinematic bicycle model:

```bash
# Test the kinematic bicycle model
python3 -m pytest src/race_stack/dual_ekf/test/test_kinematic_bicycle_model.py -v

# Test the dual EKF integration
python3 -m pytest src/race_stack/dual_ekf/test/test_dual_ekf.py -v

# Run all tests
python3 -m pytest src/race_stack/dual_ekf/test/ -v
```

### Test Coverage
- **Kinematic Model**: State prediction, Jacobian computation, validation, constraints
- **Dual EKF**: Message handling, parameter estimation, integration testing
- **Edge Cases**: Invalid inputs, boundary conditions, numerical stability

## License

MIT License

## Authors

- Mohammed Azab <mohammed@azab.io>