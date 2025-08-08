#!/usr/bin/env python3

"""
Kinematic Bicycle Model Example

This script demonstrates how to use the kinematic bicycle model
for vehicle simulation and control applications.

Author: Mohammed Azab <mohammed@azab.io>
License: MIT
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add the dual_ekf package to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from dual_ekf.kinematic_bicycle_model import KinematicBicycleModel


def simulate_straight_line():
    """Simulate straight line motion."""
    print("🚗 Simulating straight line motion...")
    
    # Initialize model
    model = KinematicBicycleModel(wheelbase=0.33)
    
    # Initial state: at origin, facing forward, 5 m/s velocity
    state = np.array([0.0, 0.0, 0.0, 5.0])  # [x, y, yaw, v]
    control = np.array([0.0, 0.0])  # [acceleration=0, steering=0]
    dt = 0.1
    
    # Simulate for 5 seconds
    states = [state.copy()]
    for i in range(50):
        state = model.predict_state(state, control, dt)
        states.append(state.copy())
    
    states = np.array(states)
    
    print(f"   Initial position: ({states[0, 0]:.2f}, {states[0, 1]:.2f})")
    print(f"   Final position: ({states[-1, 0]:.2f}, {states[-1, 1]:.2f})")
    print(f"   Distance traveled: {np.linalg.norm(states[-1, :2] - states[0, :2]):.2f} m")
    
    return states


def simulate_circular_motion():
    """Simulate circular motion with constant steering."""
    print("\n🔄 Simulating circular motion...")
    
    # Initialize model
    model = KinematicBicycleModel(wheelbase=0.33)
    
    # Initial state: at origin, facing forward, 3 m/s velocity
    state = np.array([0.0, 0.0, 0.0, 3.0])  # [x, y, yaw, v]
    control = np.array([0.0, 0.2])  # [acceleration=0, steering=0.2 rad]
    dt = 0.1
    
    # Simulate for 10 seconds (should complete roughly one circle)
    states = [state.copy()]
    for i in range(100):
        state = model.predict_state(state, control, dt)
        states.append(state.copy())
    
    states = np.array(states)
    
    print(f"   Initial position: ({states[0, 0]:.2f}, {states[0, 1]:.2f})")
    print(f"   Final position: ({states[-1, 0]:.2f}, {states[-1, 1]:.2f})")
    print(f"   Final yaw: {states[-1, 2]:.2f} rad ({np.degrees(states[-1, 2]):.1f}°)")
    
    return states


def simulate_acceleration_and_braking():
    """Simulate acceleration and braking."""
    print("\n⚡ Simulating acceleration and braking...")
    
    # Initialize model
    model = KinematicBicycleModel(wheelbase=0.33)
    
    # Initial state: at origin, facing forward, 0 m/s velocity
    state = np.array([0.0, 0.0, 0.0, 0.0])  # [x, y, yaw, v]
    dt = 0.1
    
    states = [state.copy()]
    controls = []
    
    # Phase 1: Accelerate for 3 seconds
    for i in range(30):
        control = np.array([2.0, 0.0])  # [acceleration=2 m/s², steering=0]
        controls.append(control.copy())
        state = model.predict_state(state, control, dt)
        states.append(state.copy())
    
    # Phase 2: Constant velocity for 2 seconds
    for i in range(20):
        control = np.array([0.0, 0.0])  # [acceleration=0, steering=0]
        controls.append(control.copy())
        state = model.predict_state(state, control, dt)
        states.append(state.copy())
    
    # Phase 3: Brake for 3 seconds
    for i in range(30):
        control = np.array([-2.0, 0.0])  # [acceleration=-2 m/s², steering=0]
        controls.append(control.copy())
        state = model.predict_state(state, control, dt)
        states.append(state.copy())
    
    states = np.array(states)
    controls = np.array(controls)
    
    max_velocity = np.max(states[:, 3])
    final_velocity = states[-1, 3]
    
    print(f"   Maximum velocity reached: {max_velocity:.2f} m/s")
    print(f"   Final velocity: {final_velocity:.2f} m/s")
    print(f"   Total distance: {states[-1, 0]:.2f} m")
    
    return states, controls


def test_jacobians():
    """Test Jacobian computations."""
    print("\n🧮 Testing Jacobian computations...")
    
    # Initialize model
    model = KinematicBicycleModel(wheelbase=0.33)
    
    # Test state
    state = np.array([1.0, 2.0, 0.5, 3.0])  # [x, y, yaw, v]
    control = np.array([1.0, 0.1])  # [acceleration, steering_angle]
    dt = 0.05
    
    # Compute Jacobians
    F = model.compute_state_jacobian(state, control, dt)
    G = model.compute_parameter_jacobian(state, control, dt)
    B = model.compute_control_jacobian(state, control, dt)
    
    print(f"   State Jacobian F shape: {F.shape}")
    print(f"   Parameter Jacobian G shape: {G.shape}")
    print(f"   Control Jacobian B shape: {B.shape}")
    
    # Verify Jacobian properties
    print(f"   F diagonal elements: {np.diag(F)}")
    print(f"   G non-zero elements: {np.count_nonzero(G)}")
    print(f"   B non-zero elements: {np.count_nonzero(B)}")
    
    return F, G, B


def test_validation():
    """Test input validation."""
    print("\n✅ Testing input validation...")
    
    # Initialize model
    model = KinematicBicycleModel(wheelbase=0.33)
    
    # Valid inputs
    valid_state = np.array([1.0, 2.0, 0.5, 3.0])
    valid_control = np.array([2.0, 0.1])
    
    print(f"   Valid state: {model.validate_state(valid_state)}")
    print(f"   Valid control: {model.validate_control(valid_control)}")
    
    # Invalid inputs
    invalid_state = np.array([1.0, 2.0, 0.5, -1.0])  # Negative velocity
    invalid_control = np.array([15.0, 0.1])  # Excessive acceleration
    
    print(f"   Invalid state (negative velocity): {model.validate_state(invalid_state)}")
    print(f"   Invalid control (excessive acceleration): {model.validate_control(invalid_control)}")


def plot_results(straight_states, circular_states, accel_states):
    """Plot simulation results."""
    try:
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Straight line motion
        plt.subplot(1, 3, 1)
        plt.plot(straight_states[:, 0], straight_states[:, 1], 'b-', linewidth=2)
        plt.plot(straight_states[0, 0], straight_states[0, 1], 'go', markersize=8, label='Start')
        plt.plot(straight_states[-1, 0], straight_states[-1, 1], 'ro', markersize=8, label='End')
        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        plt.title('Straight Line Motion')
        plt.legend()
        plt.grid(True)
        plt.axis('equal')
        
        # Plot 2: Circular motion
        plt.subplot(1, 3, 2)
        plt.plot(circular_states[:, 0], circular_states[:, 1], 'r-', linewidth=2)
        plt.plot(circular_states[0, 0], circular_states[0, 1], 'go', markersize=8, label='Start')
        plt.plot(circular_states[-1, 0], circular_states[-1, 1], 'ro', markersize=8, label='End')
        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        plt.title('Circular Motion')
        plt.legend()
        plt.grid(True)
        plt.axis('equal')
        
        # Plot 3: Velocity profile
        plt.subplot(1, 3, 3)
        time = np.arange(len(accel_states)) * 0.1
        plt.plot(time, accel_states[:, 3], 'g-', linewidth=2)
        plt.xlabel('Time (s)')
        plt.ylabel('Velocity (m/s)')
        plt.title('Acceleration and Braking')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('/tmp/kinematic_bicycle_simulation.png', dpi=150, bbox_inches='tight')
        print(f"\n📊 Plots saved to /tmp/kinematic_bicycle_simulation.png")
        
    except ImportError:
        print("\n📊 Matplotlib not available, skipping plots")


def main():
    """Main function to run all examples."""
    print("🚀 Kinematic Bicycle Model Examples")
    print("=" * 50)
    
    # Run simulations
    straight_states = simulate_straight_line()
    circular_states = simulate_circular_motion()
    accel_states, accel_controls = simulate_acceleration_and_braking()
    
    # Test Jacobians
    F, G, B = test_jacobians()
    
    # Test validation
    test_validation()
    
    # Plot results
    plot_results(straight_states, circular_states, accel_states)
    
    # Model info
    model = KinematicBicycleModel(wheelbase=0.33)
    info = model.get_model_info()
    
    print("\n📋 Model Information:")
    for key, value in info.items():
        print(f"   {key}: {value}")
    
    print("\n✨ All examples completed successfully!")


if __name__ == '__main__':
    main()
