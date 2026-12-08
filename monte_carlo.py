from pathlib import Path
from dataclasses import dataclass
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import (  # type: ignore[import-untyped, unused-ignore]
    solve_ivp,
)

from court import HOOP_POSITION, release_position
from optimization import optimize_launch_speed
from physics import BALL_RADIUS, DRAG_COEFFICIENT, GRAVITY, equations
from shot_detection import evaluate_shot

Array: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class MonteCarloResult:
    """Record sampled release conditions and their shot classifications."""

    speeds: Array
    elevation_degrees: Array
    aim_degrees: Array
    statuses: NDArray[np.str_]


def run_monte_carlo(
    release: Array,
    hoop: Array,
    base_speed: float,
    base_angle: float,
    n_shots: int = 1000,
    speed_sigma: float = 0.08,
    angle_sigma_degrees: float = 0.75,
    aim_sigma_degrees: float = 0.5,
    seed: int = 306,
    spin: Array | None = None,
) -> MonteCarloResult:
    """
    Simulate shots with random speed, elevation, and aiming errors.

    Parameters
    ----------
    release : Array
        Release coordinates in meters.
    hoop : Array
        Hoop center coordinates in meters.
    base_speed : float
        Optimized reference speed in m/s.
    base_angle : float
        Reference elevation angle in radians.
    n_shots : int
        Number of random trajectories to simulate.
    speed_sigma : float
        Standard deviation of release speed in m/s.
    angle_sigma_degrees : float
        Standard deviation of elevation angle in degrees.
    aim_sigma_degrees : float
        Standard deviation of horizontal aim in degrees.
    seed : int
        Random seed used to reproduce the simulation.
    spin : Array or None
        Ball angular velocity [wx, wy, wz] in rad/s.
        None represents a shot without spin.

    Returns
    -------
    MonteCarloResult
        Release conditions and corresponding classifications.
    """
    if n_shots <= 0:
        raise ValueError("n_shots must be positive.")
    if min(speed_sigma, angle_sigma_degrees, aim_sigma_degrees) < 0.0:
        raise ValueError("Standard deviations cannot be negative.")

    horizontal = hoop[:2] - release[:2]
    distance = float(np.linalg.norm(horizontal))
    if distance <= 0.0:
        raise ValueError("Release must be horizontally away from the hoop.")

    forward = horizontal / distance
    sideways = np.array([-forward[1], forward[0]])

    rng = np.random.default_rng(seed)
    speeds = rng.normal(base_speed, speed_sigma, n_shots)
    elevations = rng.normal(
        np.degrees(base_angle), angle_sigma_degrees, n_shots
    )
    aims = rng.normal(0.0, aim_sigma_degrees, n_shots)

    if np.any(speeds <= 0.0) or np.any(
            (elevations <= 0.0) | (elevations >= 90.0)):
        raise ValueError(
            "A sampled release speed or elevation angle is invalid.")

    statuses = np.empty(n_shots, dtype="U32")

    def derivatives(t: float, state: Array) -> Array:
        return equations(t, state, DRAG_COEFFICIENT, spin)

    def ground_event(t: float, state: Array) -> float:
        return float(state[2] - BALL_RADIUS)

    ground_event.terminal = True
    ground_event.direction = -1.0

    for i in range(n_shots):
        elevation = float(np.deg2rad(elevations[i]))
        aim_offset = float(np.deg2rad(aims[i]))

        aim = (
            np.cos(aim_offset) * forward
            + np.sin(aim_offset) * sideways
        )
        velocity = np.concatenate((
            speeds[i] * np.cos(elevation) * aim,
            [speeds[i] * np.sin(elevation)],
        ))
        initial_state = np.concatenate((release, velocity))

        solution = solve_ivp(
            derivatives,
            (0.0, 3.0),
            initial_state,
            events=ground_event,
            dense_output=True,
            rtol=1e-7,
            atol=1e-9,
        )
        if not solution.success or solution.sol is None:
            raise RuntimeError(f"Trajectory {i} could not be solved.")

        detection = evaluate_shot(
            solution.sol, hoop, 0.0, float(solution.t[-1])
        )
        statuses[i] = detection.status

    return MonteCarloResult(speeds, elevations, aims, statuses)


def gravity_only_speed(release: Array, hoop: Array, angle: float) -> float:
    """
    Calculate the launch speed required for a gravity-only shot.

    Parameters
    ----------
    release : Array
        Initial basketball position in meters (x, y, z).
    hoop : Array
        Hoop center position in meters (x, y, z).
    angle : float
        Basketball launch elevation angle.

    Returns
    -------
    float
        Required initial launch speed in meters per second.
    """
    distance = float(np.linalg.norm(hoop[:2] - release[:2]))
    rise = float(hoop[2] - release[2])
    denominator = 2.0 * np.cos(angle) ** 2 * (
        distance * np.tan(angle) - rise
    )
    if denominator <= 0.0:
        raise ValueError("No gravity-only solution for the selected angle.")
    return float(np.sqrt(GRAVITY * distance**2 / denominator))


def plot_monte_carlo(
    result: MonteCarloResult,
    base_speed: float,
    base_angle: float,
) -> None:
    """
    Plot the results of a basketball Monte Carlo simulation.

    Parameters
    ----------
    result : object
        Simulation results containing the shooting outcomes.
    base_speed : float
        Baseline launch speed in meters per second.
    base_angle : float
        Baseline launch elevation angle.
    """
    styles = {
        "CLEAN SWISH": ("forestgreen", "o", "Clean swish"),
        "POSSIBLE RIM CONTACT": ("darkorange", "x", "Possible rim contact"),
        "MISS": ("firebrick", "s", "Miss"),
        "NO DESCENDING CROSSING": ("gray", "+", "No descending crossing"),
    }
    fig, (ax_scatter, ax_bar) = plt.subplots(1, 2, figsize=(13, 5))
    for status, (color, marker, label) in styles.items():
        mask = result.statuses == status
        if np.any(mask):
            ax_scatter.scatter(
                result.speeds[mask] - base_speed,
                result.elevation_degrees[mask] - np.degrees(base_angle),
                color=color,
                marker=marker,
                alpha=0.7,
                label=label,
            )
    ax_scatter.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax_scatter.axvline(0.0, color="gray", linestyle="--", linewidth=1)
    ax_scatter.set_xlabel("Launch-speed error (m/s)")
    ax_scatter.set_ylabel("Elevation-angle error (degrees)")
    ax_scatter.set_title("Random release errors")
    ax_scatter.legend(fontsize=8)
    ax_scatter.grid(alpha=0.2)

    counts = [int(np.count_nonzero(result.statuses == status))
              for status in styles]
    colors = [style[0] for style in styles.values()]
    names = ["Swish", "Rim contact", "Miss", "No crossing"]
    ax_bar.bar(names, counts, color=colors)
    ax_bar.set_ylabel("Number of shots")
    ax_bar.set_title("Shot outcomes")
    ax_bar.tick_params(axis="x", labelrotation=20)
    ax_bar.set_ylim(0.0, max(counts) * 1.15 + 1)
    for i, count in enumerate(counts):
        ax_bar.text(i, count + 1, str(count), ha="center")

    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/monte_carlo_outcomes.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    release = release_position(0.0, -8.0, height=2.10)
    hoop = HOOP_POSITION
    angle = float(np.deg2rad(50.0))

    ideal_speed = gravity_only_speed(release, hoop, angle)
    optimized_speed = optimize_launch_speed(release, hoop, angle, ideal_speed)

    # Sanity check: with no random errors, identical optimized shots swish.
    ideal_trials = run_monte_carlo(
        release, hoop, optimized_speed, angle,
        n_shots=5,
        speed_sigma=0.0,
        angle_sigma_degrees=0.0,
        aim_sigma_degrees=0.0,
    )
    if not np.all(ideal_trials.statuses == "CLEAN SWISH"):
        raise AssertionError("The exact optimized shots should swish.")

    results = run_monte_carlo(
        release, hoop, optimized_speed, angle,
        n_shots=1000, speed_sigma=0.08,
        angle_sigma_degrees=0.75, aim_sigma_degrees=0.5,
        seed=306,
    )

    n = len(results.statuses)
    makes = int(np.count_nonzero(results.statuses == "CLEAN SWISH"))
    contacts = int(
        np.count_nonzero(
            results.statuses == "POSSIBLE RIM CONTACT"))
    misses = int(np.count_nonzero(results.statuses == "MISS"))
    no_crossings = int(
        np.count_nonzero(
            results.statuses == "NO DESCENDING CROSSING"))
    clean_rate = makes / n

    print("\nMonte Carlo shooting analysis:")
    print(f"Release position: {release}")
    print(f"Optimized reference speed: {optimized_speed:.4f} m/s")
    print(f"Number of simulations: {n}")
    print(f"Clean swishes: {makes}")
    print(f"Possible rim contacts: {contacts}")
    print(f"Misses: {misses}")
    print(f"No descending rim crossing: {no_crossings}")
    print(f"Estimated clean-swish rate: {clean_rate:.1%}")
    print("Zero-error sanity check: passed (5 clean swishes)")
    plot_monte_carlo(results, optimized_speed, angle)
    print("Saved figure: figures/monte_carlo_outcomes.png")
