"""Map simulated clean-swish rates across an NBA half-court."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from court import HOOP_POSITION, plot_half_court, release_position
from monte_carlo import gravity_only_speed, run_monte_carlo
from optimization import optimize_launch_speed

Array = NDArray[np.float64]

# Shooting conditions held constant across the court
RELEASE_HEIGHT = 2.10  # m
LAUNCH_ANGLE = float(np.deg2rad(50.0))
SPEED_SIGMA = 0.08  # m/s
ELEVATION_SIGMA = 0.75  # degrees
AIM_SIGMA = 0.50  # degrees
RANDOM_SEED = 306


def validate_shot_detection() -> None:
    """Check that ideal shots swish and large aiming errors can miss."""
    release = release_position(0.0, -8.0, RELEASE_HEIGHT)
    ideal_speed = gravity_only_speed(release, HOOP_POSITION, LAUNCH_ANGLE)
    speed = optimize_launch_speed(
        release, HOOP_POSITION, LAUNCH_ANGLE, ideal_speed
    )

    # Identical optimized shots should all pass cleanly through the hoop.
    accurate = run_monte_carlo(
        release, HOOP_POSITION, speed, LAUNCH_ANGLE,
        n_shots=3,
        speed_sigma=0.0,
        angle_sigma_degrees=0.0,
        aim_sigma_degrees=0.0,
        seed=RANDOM_SEED,
    )
    if not np.all(accurate.statuses == "CLEAN SWISH"):
        raise AssertionError("The zero-error shots did not all swish.")

    # Deliberately very inaccurate aiming must produce some clear misses.
    inaccurate = run_monte_carlo(
        release, HOOP_POSITION, speed, LAUNCH_ANGLE,
        n_shots=30,
        speed_sigma=0.0,
        angle_sigma_degrees=0.0,
        aim_sigma_degrees=20.0,
        seed=RANDOM_SEED,
    )
    n_misses = int(np.count_nonzero(inaccurate.statuses == "MISS"))
    if n_misses == 0:
        raise AssertionError(
            "Wide aiming errors produced no misses; inspect the detector."
        )
    print(f"Detector sanity checks passed ({n_misses} clear misses).")


def calculate_heatmap(
    n_shots: int = 100,
) -> tuple[Array, Array, Array]:
    """
    Estimate clean-swish rates on a grid of shooting locations.

    Parameters
    ----------
    n_shots : int
        Number of randomized trials per shooting location.

    Returns
    -------
    tuple[Array, Array, Array]
        Horizontal coordinates, longitudinal coordinates,
        and a two-dimensional array of clean-swish rates.
    """
    if n_shots <= 0:
        raise ValueError("n_shots must be positive.")

    # Keep the first heat map in the area supported by our current optimizer.
    # Include mid-range, wing, and three-point locations.
    x_positions = np.linspace(-6.0, 6.0, 7)
    y_positions = np.linspace(-11.5, -5.5, 5)
    clean_rates = np.full(
        (len(y_positions), len(x_positions)), np.nan,
        dtype=np.float64,
    )

    for row, y in enumerate(y_positions):
        for column, x in enumerate(x_positions):
            release = release_position(
                float(x), float(y), height=RELEASE_HEIGHT
            )

            # Solve for a center-hoop shot with aerodynamic drag.
            ideal_speed = gravity_only_speed(
                release, HOOP_POSITION, LAUNCH_ANGLE
            )
            try:
                optimized_speed = optimize_launch_speed(
                    release, HOOP_POSITION, LAUNCH_ANGLE, ideal_speed
                )
            except (ValueError, RuntimeError) as error:
                print(f"Skipping ({x:.1f}, {y:.1f}): {error}")
                continue

            # Identical random seed means the same release-error samples
            # are used at every court location for a paired comparison.
            results = run_monte_carlo(
                release,
                HOOP_POSITION,
                optimized_speed,
                LAUNCH_ANGLE,
                n_shots=n_shots,
                speed_sigma=SPEED_SIGMA,
                angle_sigma_degrees=ELEVATION_SIGMA,
                aim_sigma_degrees=AIM_SIGMA,
                seed=RANDOM_SEED,
            )
            rate = float(np.mean(results.statuses == "CLEAN SWISH"))
            clean_rates[row, column] = rate
            print(
                f"Position ({x:+.1f}, {y:+.1f}) m: "
                f"{rate:.1%} clean swishes "
                f"({n_shots} shots, speed {optimized_speed:.2f} m/s)"
            )

    return x_positions, y_positions, clean_rates


def plot_heatmap(
    x_positions: Array,
    y_positions: Array,
    clean_rates: Array,
    n_shots: int,
) -> None:
    """Save a color-coded half-court plot of clean-swish probabilities."""
    dx = float(x_positions[1] - x_positions[0])
    dy = float(y_positions[1] - y_positions[0])
    x_edges = np.concatenate((
        x_positions - dx / 2.0,
        [x_positions[-1] + dx / 2.0],
    ))
    y_edges = np.concatenate((
        y_positions - dy / 2.0,
        [y_positions[-1] + dy / 2.0],
    ))

    fig, ax = plt.subplots(figsize=(9, 10))
    colors = ax.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(clean_rates),
        cmap="viridis",
        vmin=0.0,
        vmax=max(0.4, float(np.nanmax(clean_rates)) * 1.05),
        shading="flat",
        alpha=0.88,
        zorder=0,
    )
    plot_half_court(ax)
    ax.set_title(
        f"Simulated Clean-Swish Rate by Court Position\n"
        f"{n_shots} shots per location, 50° elevation, no spin"
    )
    ax.set_xlim(-8.0, 8.0)
    ax.set_ylim(-13.0, 2.2)

    colorbar = fig.colorbar(colors, ax=ax, shrink=0.75, pad=0.03)
    colorbar.set_label("Estimated clean-swish probability")
    fig.tight_layout()

    Path("figures").mkdir(parents=True, exist_ok=True)
    destination = Path("figures/shooting_probability_heatmap.png")
    fig.savefig(destination, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {destination}")


def main() -> None:
    """Run detector checks, simulations, and court heat-map plotting."""
    validate_shot_detection()
    n_shots = 300
    x_positions, y_positions, rates = calculate_heatmap(n_shots)
    valid = np.isfinite(rates)
    if not np.any(valid):
        raise RuntimeError("No heat-map locations were simulated successfully.")

    print("\nHeat-map summary:")
    print(f"Locations calculated: {np.count_nonzero(valid)}/{rates.size}")
    print(f"Simulations per location: {n_shots}")
    print(f"Lowest clean-swish rate: {np.nanmin(rates):.1%}")
    print(f"Highest clean-swish rate: {np.nanmax(rates):.1%}")
    plot_heatmap(x_positions, y_positions, rates, n_shots)

    # Preserve the numerical data used to generate the figure.
    x_grid, y_grid = np.meshgrid(x_positions, y_positions)
    table = np.column_stack((
        x_grid.ravel(),
        y_grid.ravel(),
        rates.ravel(),
        np.full(rates.size, n_shots),
    ))
    destination = Path("figures/shooting_probability_grid.csv")
    np.savetxt(
        destination, table, delimiter=",",
        header="x_m,y_m,clean_swish_rate,n_shots",
        comments="", fmt=["%.3f", "%.3f", "%.5f", "%d"],
    )
    print(f"Saved data: {destination}")


if __name__ == "__main__":
    main()
