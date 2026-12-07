"""Simulate and visualize a three-dimensional basketball shot."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import (  # type: ignore[import-untyped, unused-ignore]
    solve_ivp,
)

from physics import DRAG_COEFFICIENT, GRAVITY, equations
from optimization import (
    optimize_launch_speed,
    optimize_spin_shot,
    rim_crossing,
)
from court import (
    HOOP_POSITION,
    RIM_RADIUS,
    is_three_pointer,
    plot_court_3d,
    release_position,
    shot_distance,
)
from shot_detection import evaluate_shot


def main() -> None:
    """Calculate, validate, and plot a basketball trajectory."""

    # NBA basketball hoop geometry
    hoop = HOOP_POSITION.copy()
    rim_radius = RIM_RADIUS

    # Available shooting positions (x, y) in meters
    shooting_locations = {
        "example": (-3.0, -6.0),
        "free_throw": (0.0, -4.191),
        "mid_range": (-3.0, -5.0),
        "top_three": (0.0, -8.0),
        "corner_three": (7.0, -2.0),
    }

    # Select which shot to simulate
    shot_name = "top_three"

    # Obtain the chosen shooting coordinates
    x, y = shooting_locations[shot_name]

    # Create the three-dimensional release position
    release = release_position(x, y, height=2.10)

    # Calculate court-based shooting information
    distance_to_hoop = shot_distance(release)
    three_pointer = is_three_pointer(release)

    print(f"Selected shot: {shot_name}")
    print(f"Release position: {release}")
    print(f"Distance to hoop: {distance_to_hoop:.3f} m")
    print(f"Three-pointer: {three_pointer}")
    print()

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
        dense_output=True,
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
    rim_z = np.full_like(theta, hoop[2])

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

    # Add the NBA court beneath the trajectories
    plot_court_3d(ax)

    # Save the plot
    Path("figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig("figures/trajectory_optimized_comparison.png", dpi=200)

    plt.close(fig)

    print("Saved figure: figures/trajectory_optimized_comparison.png")

    # Compare different basketball spin conditions
    spin_rate = 2.0  # revolutions per second

    # Vertical direction
    up = np.array([0.0, 0.0, 1.0])

    # Horizontal direction toward the hoop
    forward = np.concatenate((direction, [0.0]))

    # Backspin axis is perpendicular to forward and up
    backspin_axis = np.cross(forward, up)

    # Convert revolutions per second to radians per second
    backspin = 2.0 * np.pi * spin_rate * backspin_axis

    # Sidespin rotates about the vertical axis
    sidespin = 2.0 * np.pi * spin_rate * up

    # Simulate the optimized shot with backspin
    backspin_solution = solve_ivp(
        equations,
        (0.0, float(times[-1])),
        optimized_initial_state,
        args=(DRAG_COEFFICIENT, backspin),
        t_eval=times,
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )

    # Simulate the optimized shot with sidespin
    sidespin_solution = solve_ivp(
        equations,
        (0.0, float(times[-1])),
        optimized_initial_state,
        args=(DRAG_COEFFICIENT, sidespin),
        t_eval=times,
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )

    if (
        not backspin_solution.success
        or backspin_solution.sol is None
        or not sidespin_solution.success
        or sidespin_solution.sol is None
    ):
        raise RuntimeError("Spin simulation failed.")

    # Compare spin trajectories at the no-spin hoop time
    backspin_position = backspin_solution.sol(optimized_time)[:3]
    sidespin_position = sidespin_solution.sol(optimized_time)[:3]

    # Vertical displacement caused by backspin
    backspin_height_change = (
        backspin_position[2] - hoop[2]
    )

    # Unit vector perpendicular to the shooting direction
    lateral_direction = np.array([
        -direction[1],
        direction[0],
    ])

    # Sideways displacement caused by sidespin
    sidespin_lateral_change = float(
        np.dot(
            sidespin_position[:2] - hoop[:2],
            lateral_direction,
        )
    )

    print("\nSpin comparison:")
    print(f"Spin rate: {spin_rate:.1f} rev/s")
    print(
        f"Backspin vertical change: "
        f"{backspin_height_change:.4f} m"
    )
    print(
        f"Sidespin lateral change: "
        f"{sidespin_lateral_change:.4f} m"
    )

    # Create a new figure for spin comparison
    fig_spin = plt.figure(figsize=(10, 7))
    ax_spin = fig_spin.add_subplot(111, projection="3d")

    # Optimized shot without spin
    ax_spin.plot(
        optimized_solution.y[0],
        optimized_solution.y[1],
        optimized_solution.y[2],
        color="royalblue",
        linewidth=2.5,
        label="No spin",
    )

    # Optimized shot with backspin
    ax_spin.plot(
        backspin_solution.y[0],
        backspin_solution.y[1],
        backspin_solution.y[2],
        color="green",
        linewidth=2.5,
        label="Backspin",
    )

    # Optimized shot with sidespin
    ax_spin.plot(
        sidespin_solution.y[0],
        sidespin_solution.y[1],
        sidespin_solution.y[2],
        color="purple",
        linewidth=2.5,
        label="Sidespin",
    )

    # Draw the basketball hoop
    ax_spin.plot(
        rim_x,
        rim_y,
        rim_z,
        color="darkorange",
        linewidth=3,
        label="Basketball hoop",
    )

    # Mark the initial release point
    ax_spin.scatter(
        *release,
        color="black",
        s=60,
        label="Release point",
    )

    ax_spin.set_xlabel("X position (m)")
    ax_spin.set_ylabel("Y position (m)")
    ax_spin.set_zlabel("Height (m)")
    ax_spin.set_title("3D Basketball Spin Comparison")
    ax_spin.legend()

    # Add the NBA court beneath the spin trajectories
    plot_court_3d(ax_spin)

    fig_spin.tight_layout()
    fig_spin.savefig(
        "figures/trajectory_spin_comparison.png",
        dpi=200,
    )

    plt.close(fig_spin)

    print("Saved figure: figures/trajectory_spin_comparison.png")

    # Optimize a shot with backspin
    backspin_speed = optimize_launch_speed(
        release,
        hoop,
        angle,
        speed,
        spin=backspin,
    )

    backspin_time, backspin_state = rim_crossing(
        backspin_speed,
        release,
        hoop,
        angle,
        spin=backspin,
    )

    # Optimize a shot with sidespin
    sidespin_speed, sidespin_aim = optimize_spin_shot(
        release,
        hoop,
        angle,
        optimized_speed,
        sidespin,
    )

    sidespin_time, sidespin_state = rim_crossing(
        sidespin_speed,
        release,
        hoop,
        angle,
        spin=sidespin,
        aim_offset=sidespin_aim,
    )

    # Compare optimized shooting conditions
    print("\nSpin-adjusted optimization:")
    print(f"No-spin speed: {optimized_speed:.4f} m/s")
    print(f"Backspin speed: {backspin_speed:.4f} m/s")
    print(f"Sidespin speed: {sidespin_speed:.4f} m/s")
    print(
        f"Sidespin aiming correction: "
        f"{np.degrees(sidespin_aim):.4f} degrees"
    )

    print(f"Backspin crossing time: {backspin_time:.4f} s")
    print(f"Sidespin crossing time: {sidespin_time:.4f} s")

    print(f"Backspin hoop position: {backspin_state[:3]}")
    print(f"Sidespin hoop position: {sidespin_state[:3]}")

    # Verify horizontal alignment with the hoop
    backspin_error = np.linalg.norm(
        backspin_state[:2] - hoop[:2]
    )

    sidespin_error = np.linalg.norm(
        sidespin_state[:2] - hoop[:2]
    )

    assert backspin_error < 1e-5
    assert sidespin_error < 1e-5

    # Detect whether each shot passes cleanly through the hoop
    original_result = evaluate_shot(
        drag_solution.sol,
        hoop,
        0.0,
        float(times[-1]),
    )

    optimized_result = evaluate_shot(
        optimized_solution.sol,
        hoop,
        0.0,
        float(times[-1]),
    )

    print("\nShot success detection:")
    print(f"Original drag shot: {original_result.status}")
    print(f"Optimized shot: {optimized_result.status}")

    print(
        f"Optimized center offset: "
        f"{optimized_result.center_offset:.5f} m"
    )

    print(
        f"Minimum rim clearance: "
        f"{optimized_result.minimum_clearance:.5f} m"
    )


if __name__ == "__main__":
    main()
