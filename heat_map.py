"""Map clean-swish probabilities and release angles across an NBA court."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from typing import TypeAlias

from court import HOOP_POSITION, plot_half_court, release_position
from monte_carlo import gravity_only_speed, run_monte_carlo
from optimization import optimize_launch_speed

Array: TypeAlias = NDArray[np.float64]

RELEASE_HEIGHT = 2.10  # meters
SPEED_SIGMA = 0.08  # m/s
ELEVATION_SIGMA = 0.75  # degrees
AIM_SIGMA = 0.50  # degrees
SEARCH_SEED = 306
VALIDATION_SEED = 1306

# Candidate angles; the search selects one of these, not a continuous optimum.
ANGLE_CANDIDATES = np.array(
    [45.0, 50.0, 55.0, 60.0, 65.0, 70.0], dtype=np.float64
)

# Include wing threes, corner threes, midrange, baseline, and close shots.
X_POSITIONS = np.array(
    [-6.8, -5.2, -3.6, -2.0, 0.0, 2.0, 3.6, 5.2, 6.8],
    dtype=np.float64,
)
Y_POSITIONS = np.array(
    [-11.5, -10.0, -8.5, -7.0, -5.5, -4.0,
     -2.5, -2.0, -1.0, -0.5, 0.0],
    dtype=np.float64,
)


def validate_shot_detection() -> None:
    """Verify that accurate shots swish and large aiming errors miss."""
    release = release_position(0.0, -8.0, RELEASE_HEIGHT)
    angle = float(np.deg2rad(50.0))
    ideal_speed = gravity_only_speed(release, HOOP_POSITION, angle)
    speed = optimize_launch_speed(
        release, HOOP_POSITION, angle, ideal_speed
    )

    accurate = run_monte_carlo(
        release, HOOP_POSITION, speed, angle,
        n_shots=3, speed_sigma=0.0,
        angle_sigma_degrees=0.0, aim_sigma_degrees=0.0,
        seed=SEARCH_SEED,
    )
    if not np.all(accurate.statuses == "CLEAN SWISH"):
        raise AssertionError("The zero-error shots did not all swish.")

    inaccurate = run_monte_carlo(
        release, HOOP_POSITION, speed, angle,
        n_shots=30, speed_sigma=0.0,
        angle_sigma_degrees=0.0, aim_sigma_degrees=20.0,
        seed=SEARCH_SEED,
    )
    misses = int(np.count_nonzero(inaccurate.statuses == "MISS"))
    if misses == 0:
        raise AssertionError("Large aiming errors did not produce a miss.")
    print(f"Detector sanity checks passed ({misses} clear misses).")


def clean_swish_rate(
    release: Array,
    speed: float,
    angle: float,
    n_shots: int,
    seed: int,
) -> float:
    """
    Estimate clean-swish probability for the specified launch conditions.

    Parameters
    ----------
    release : Array
        Three-dimensional release position in meters.
    speed : float
        Mean launch speed in m/s.
    angle : float
        Mean launch elevation in radians.
    n_shots : int
        Number of Monte Carlo trajectories.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    float
        Fraction of trajectories classified as clean swishes.
    """
    result = run_monte_carlo(
        release, HOOP_POSITION, speed, angle,
        n_shots=n_shots,
        speed_sigma=SPEED_SIGMA,
        angle_sigma_degrees=ELEVATION_SIGMA,
        aim_sigma_degrees=AIM_SIGMA,
        seed=seed,
    )
    return float(np.mean(result.statuses == "CLEAN SWISH"))


def speed_for_angle(release: Array, angle_degrees: float) -> float:
    """
    Compute an aerodynamic-drag-corrected launch speed.

    Parameters
    ----------
    release : Array
        Three-dimensional release position in meters.
    angle_degrees : float
        Launch elevation angle in degrees.

    Returns
    -------
    float
        Optimized launch speed in m/s.

    Raises
    ------
    ValueError
        If a gravity-only shot is geometrically impossible at the angle.
    RuntimeError
        If the numerical optimizer cannot find a valid crossing.
    """
    angle = float(np.deg2rad(angle_degrees))
    ideal_speed = gravity_only_speed(release, HOOP_POSITION, angle)
    return optimize_launch_speed(
        release, HOOP_POSITION, angle, ideal_speed
    )


def calculate_maps(
    search_shots: int = 12,
    validation_shots: int = 40,
) -> tuple[Array, Array, Array, Array, Array]:
    """
    Compare fixed-angle and angle-selected shots on a position grid.

    Parameters
    ----------
    search_shots : int
        Monte Carlo shots per trial angle in the selection stage.
    validation_shots : int
        Independent Monte Carlo shots per final selected angle and
        fixed-angle reference at each position.

    Returns
    -------
    tuple[Array, Array, Array, Array, Array]
        X coordinates, Y coordinates, fixed-50-degree swish rates,
        selected-angle swish rates, and selected angles in degrees.
    """
    if search_shots <= 0 or validation_shots <= 0:
        raise ValueError("Both Monte Carlo sample sizes must be positive.")

    shape = (len(Y_POSITIONS), len(X_POSITIONS))
    fixed_rates = np.full(shape, np.nan, dtype=np.float64)
    optimized_rates = np.full(shape, np.nan, dtype=np.float64)
    selected_angles = np.full(shape, np.nan, dtype=np.float64)

    for row, y in enumerate(Y_POSITIONS):
        for column, x in enumerate(X_POSITIONS):
            distance = float(np.hypot(x, y))
            if distance < 0.8:
                # A ball at the hoop's center has no horizontal aim direction.
                print(f"Skipping ({x:+.1f}, {y:+.1f}): under the hoop")
                continue

            release = release_position(
                float(x), float(y), height=RELEASE_HEIGHT
            )
            best_rate = -1.0
            best_angle = float("nan")
            best_speed = float("nan")
            fixed_speed: float | None = None

            for angle_degrees in ANGLE_CANDIDATES:
                try:
                    speed = speed_for_angle(release, float(angle_degrees))
                except (ValueError, RuntimeError):
                    # Very close positions cannot be reached by shallow arcs.
                    continue

                if angle_degrees == 50.0:
                    fixed_speed = speed

                search_rate = clean_swish_rate(
                    release, speed, float(np.deg2rad(angle_degrees)),
                    search_shots, SEARCH_SEED,
                )
                if search_rate > best_rate:
                    best_rate = search_rate
                    best_angle = float(angle_degrees)
                    best_speed = speed

            if not np.isfinite(best_angle):
                print(f"Skipping ({x:+.1f}, {y:+.1f}): no valid angle")
                continue

            # These trials do not reuse the random sample used to pick the
            # angle, avoiding direct selection bias in the displayed rates.
            optimized_rate = clean_swish_rate(
                release, best_speed, float(np.deg2rad(best_angle)),
                validation_shots, VALIDATION_SEED,
            )
            optimized_rates[row, column] = optimized_rate
            selected_angles[row, column] = best_angle

            if fixed_speed is not None:
                fixed_rates[row, column] = clean_swish_rate(
                    release, fixed_speed, float(np.deg2rad(50.0)),
                    validation_shots, VALIDATION_SEED,
                )

            fixed_label = (
                f"{fixed_rates[row, column]:.1%}"
                if fixed_speed is not None else "not feasible"
            )
            print(
                f"({x:+.1f}, {y:+.1f}) m: "
                f"best tested angle {best_angle:.0f} deg, "
                f"validated swish rate {optimized_rate:.1%}, "
                f"fixed-50 rate {fixed_label}",
                flush=True,
            )

    return (
        X_POSITIONS, Y_POSITIONS,
        fixed_rates, optimized_rates, selected_angles,
    )


def cell_edges(centers: Array) -> Array:
    """
    Calculate nonuniform pcolormesh cell boundaries from sample centers.

    Parameters
    ----------
    centers : Array
        Sorted, increasing coordinate locations.

    Returns
    -------
    Array
        Cell boundaries, one more than the number of centers.
    """
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    return np.concatenate((
        [centers[0] - (midpoints[0] - centers[0])],
        midpoints,
        [centers[-1] + (centers[-1] - midpoints[-1])],
    ))


def plot_grid(
    x_positions: Array,
    y_positions: Array,
    values: Array,
    title: str,
    filename: str,
    colorbar_label: str,
    vmin: float,
    vmax: float,
    cmap: str = "viridis",
) -> None:
    """
    Plot simulation values as colored rectangles on an NBA half-court.

    Parameters
    ----------
    x_positions : Array
        Sampled horizontal coordinates in meters.
    y_positions : Array
        Sampled longitudinal coordinates in meters.
    values : Array
        Two-dimensional results corresponding to sampled coordinates.
    title : str
        Figure title.
    filename : str
        Relative destination filename.
    colorbar_label : str
        Units and meaning of the color scale.
    vmin : float
        Lower color-scale bound.
    vmax : float
        Upper color-scale bound.
    cmap : str
        Matplotlib colormap name.

    Returns
    -------
    None
        Writes the figure and closes it.
    """
    fig, ax = plt.subplots(figsize=(9, 10))
    plot_half_court(ax)
    mesh = ax.pcolormesh(
        cell_edges(x_positions),
        cell_edges(y_positions),
        np.ma.masked_invalid(values),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="flat",
        alpha=0.74,
        zorder=1,
    )
    ax.set_title(title)
    ax.set_xlim(-8.0, 8.0)
    ax.set_ylim(-13.0, 2.2)
    fig.colorbar(
        mesh, ax=ax, shrink=0.75, pad=0.03,
        label=colorbar_label,
    )
    fig.tight_layout()
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {destination}")


def main() -> None:
    """Validate the detector, compare court locations, and save figures."""
    validate_shot_detection()

    # For a quicker smoke test, reduce to 3 and 10 temporarily.
    search_shots = 12
    validation_shots = 40

    x, y, fixed_rates, optimized_rates, angles = calculate_maps(
        search_shots=search_shots,
        validation_shots=validation_shots,
    )
    valid = np.isfinite(optimized_rates)
    if not np.any(valid):
        raise RuntimeError("No valid shooting positions were found.")

    print("\nHeat-map summary:")
    print(f"Successful locations: {np.count_nonzero(valid)}/{valid.size}")
    print(f"Optimized-rate range: {np.nanmin(optimized_rates):.1%} "
          f"to {np.nanmax(optimized_rates):.1%}")

    plot_grid(
        x, y, fixed_rates,
        "Clean-Swish Rate: Fixed 50-Degree Launch",
        "figures/shooting_probability_fixed50.png",
        "Estimated clean-swish probability",
        0.0, 1.0,
    )
    plot_grid(
        x, y, optimized_rates,
        "Clean-Swish Rate: Selected Launch Angle",
        "figures/shooting_probability_heatmap.png",
        "Estimated clean-swish probability",
        0.0, 1.0,
    )
    plot_grid(
        x, y, angles,
        "Best Tested Launch Angle by Court Location",
        "figures/shooting_launch_angle_heatmap.png",
        "Selected release angle (degrees)",
        float(ANGLE_CANDIDATES[0]),
        float(ANGLE_CANDIDATES[-1]),
        cmap="plasma",
    )

    # Save a reusable table for the final report.
    x_grid, y_grid = np.meshgrid(x, y)
    table = np.column_stack((
        x_grid.ravel(), y_grid.ravel(),
        fixed_rates.ravel(), optimized_rates.ravel(),
        angles.ravel(),
    ))
    destination = Path("figures/shooting_probability_grid.csv")
    np.savetxt(
        destination,
        table,
        delimiter=",",
        header="x_m,y_m,fixed50_rate,selected_angle_rate,angle_deg",
        comments="",
        fmt=["%.3f", "%.3f", "%.5f", "%.5f", "%.1f"],
    )

    print(f"Saved data: {destination}")


if __name__ == "__main__":
    main()
