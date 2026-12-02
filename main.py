"""Simulate and visualize a three-dimensional basketball shot."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from physics import DRAG_COEFFICIENT, GRAVITY, equations
from optimization import optimize_launch_speed, rim_crossing


def main() -> None:
    """Calculate, validate, and plot a basketball trajectory."""

    # NBA hoop dimensions in meters
    hoop_height = 3.048
    rim_radius = 0.2286

    # Initial ball position (x, y, z)
    release = np.array([-3.0, -6.0, 2.10])

    # Hoop center position
    hoop = np.array([0.0, 0.0, hoop_height])

    # Launch angle in radians
    angle = np.radians(50.0)

    # Horizontal distance to the basket
    horizontal = hoop[:2] - release[:2]
    distance = np.linalg.norm(horizontal)

    # Difference between hoop and release height
    height_difference = hoop[2] - release[2]

    # Calculate required launch speed
    speed = np.sqrt(
        GRAVITY * distance**2
        / (
            2.0
            * np.cos(angle)**2
            * (distance * np.tan(angle) - height_difference)
        )
    )

    # Horizontal direction toward the hoop
    direction = horizontal / distance

    # Initial velocity components
    vx = speed * np.cos(angle) * direction[0]
    vy = speed * np.cos(angle) * direction[1]
    vz = speed * np.sin(angle)

    velocity = np.array([vx, vy, vz])

    # Combine position and velocity
    initial_state = np.concatenate((release, velocity))

    # Time required to reach the hoop horizontally
    flight_time = distance / (speed * np.cos(angle))

    # Numerically integrate the equations of motion
    solution = solve_ivp(
        equations,
        (0.0, 1.3 * flight_time),
        initial_state,
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )

    if not solution.success or solution.sol is None:
        raise RuntimeError("ODE integration failed.")

    # Simulate the same shot with aerodynamic drag
    drag_solution = solve_ivp(
        equations,
        (0.0, 1.3 * flight_time),
        initial_state,
        args=(DRAG_COEFFICIENT,),
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )

    if not drag_solution.success or drag_solution.sol is None:
        raise RuntimeError("Drag simulation failed.")

    # Evaluate both trajectories at 200 time points
    times = np.linspace(0.0, 1.3 * flight_time, 200)

    # Gravity-only trajectory
    trajectory = solution.sol(times)

    # Gravity and aerodynamic drag trajectory
    drag_trajectory = drag_solution.sol(times)

    x = trajectory[0]
    y = trajectory[1]
    z = trajectory[2]

    # Numerical ball position when it reaches the hoop
    position_at_hoop = solution.sol(flight_time)[:3]

    # Analytical position at the same time
    analytical = release + velocity * flight_time
    analytical[2] -= 0.5 * GRAVITY * flight_time**2

    # Numerical integration error
    error = np.linalg.norm(position_at_hoop - analytical)

    print(f"Launch speed: {speed:.4f} m/s")
    print(f"Launch angle: {np.degrees(angle):.1f} degrees")
    print(f"Time to hoop: {flight_time:.4f} s")
    print(f"Position at hoop: {position_at_hoop}")
    print(f"Numerical error: {error:.3e} m")

    assert error < 1e-6

     # Calculate the ball's position with drag
    drag_position = drag_solution.sol(flight_time)[:3]

    # Compare the gravity-only and drag trajectories
    difference = np.linalg.norm(
        position_at_hoop - drag_position
    )

    vertical_difference = (
        position_at_hoop[2] - drag_position[2]
    )

    print("\nAerodynamic drag comparison:")
    print(f"Position with drag: {drag_position}")
    print(f"Total position difference: {difference:.4f} m")
    print(f"Vertical difference: {vertical_difference:.4f} m")

 # Optimize the release speed while keeping the angle fixed
    optimized_speed = optimize_launch_speed(
        release,
        hoop,
        angle,
        speed,
    )

    # Get the optimized ball state at rim height
    optimized_time, optimized_state = rim_crossing(
        optimized_speed,
        release,
        hoop,
        angle,
    )

    print("\nLaunch speed optimization:")
    print(f"Original speed: {speed:.4f} m/s")
    print(f"Optimized speed: {optimized_speed:.4f} m/s")
    print(f"Speed increase: {optimized_speed - speed:.4f} m/s")
    print(f"Time to hoop: {optimized_time:.4f} s")
    print(f"Optimized hoop position: {optimized_state[:3]}")
    print(f"Vertical speed at hoop: {optimized_state[5]:.4f} m/s")

    # Construct the optimized initial velocity
    optimized_velocity = np.array([
        optimized_speed * np.cos(angle) * direction[0],
        optimized_speed * np.cos(angle) * direction[1],
        optimized_speed * np.sin(angle),
    ])

    optimized_initial_state = np.concatenate(
        (release, optimized_velocity)
    )

    # Simulate the complete optimized trajectory for plotting
    optimized_solution = solve_ivp(
        equations,
        (0.0, 1.3 * flight_time),
        optimized_initial_state,
        args=(DRAG_COEFFICIENT,),
        t_eval=times,
        rtol=1e-9,
        atol=1e-11,
    )

    if not optimized_solution.success:
        raise RuntimeError("Optimized trajectory simulation failed.")

    # Create a 3D figure
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Plot basketball trajectory
    ax.plot(
        x,
        y,
        z,
        color="royalblue",
        linewidth=2.5,
        label="Gravity only",
    )

    # Plot the trajectory including aerodynamic drag
    ax.plot(
        drag_trajectory[0],
        drag_trajectory[1],
        drag_trajectory[2],
        color="purple",
        linestyle="--",
        linewidth=2.5,
        label="Gravity + drag",
    )

     # Plot the optimized trajectory with aerodynamic drag
    ax.plot(
        optimized_solution.y[0],
        optimized_solution.y[1],
        optimized_solution.y[2],
        color="green",
        linestyle="-.",
        linewidth=2.5,
        label="Optimized gravity + drag",
    )

    # Mark release position
    ax.scatter(
        *release,
        color="green",
        s=70,
        label="Release point",
    )

    # Mark the position of the ball at the hoop
    ax.scatter(
        *position_at_hoop,
        color="red",
        s=60,
        label="Ball at hoop",
    )

    # Draw the basketball rim
    theta = np.linspace(0.0, 2.0 * np.pi, 100)

    rim_x = rim_radius * np.cos(theta)
    rim_y = rim_radius * np.sin(theta)
    rim_z = np.full_like(theta, hoop_height)

    ax.plot(
        rim_x,
        rim_y,
        rim_z,
        color="darkorange",
        linewidth=3,
        label="Basketball hoop",
    )

    # Labels and formatting
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_zlabel("Height (m)")
    ax.set_title("3D Basketball Projectile Motion")
    ax.legend()

    # Save the plot
    Path("figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig("figures/trajectory_optimized_comparison.png", dpi=200)

    plt.close(fig)

    print("Saved figure: figures/trajectory_optimized_comparison.png")

if __name__ == "__main__":
    main()
