"""Compare basketball clean-swish rates with and without backspin."""

from pathlib import Path
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np

from court import HOOP_POSITION, release_position
from monte_carlo import MonteCarloResult, gravity_only_speed, run_monte_carlo
from optimization import optimize_launch_speed
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]


def main() -> None:
    """Simulate matched release errors for no-spin and backspin shots."""
    # The comparison uses an 8-meter, above-the-break three-pointer.
    release = release_position(0.0, -8.0, height=2.10)
    hoop = HOOP_POSITION
    angle = float(np.deg2rad(50.0))
    spin_rate = 2.0  # Revolutions per second

    # Spin points sideways so the Magnus force lifts the moving ball.
    horizontal = hoop[:2] - release[:2]
    forward = horizontal / np.linalg.norm(horizontal)
    forward_3d = np.array([forward[0], forward[1], 0.0])
    upward = np.array([0.0, 0.0, 1.0])
    backspin_axis = np.cross(forward_3d, upward)
    backspin = 2.0 * np.pi * spin_rate * backspin_axis

    # Give each condition its own optimized launch speed.
    ideal_speed = gravity_only_speed(release, hoop, angle)
    no_spin_speed = optimize_launch_speed(
        release, hoop, angle, ideal_speed
    )
    backspin_speed = optimize_launch_speed(
        release, hoop, angle, ideal_speed, spin=backspin
    )

    def matched_trials(speed: float, spin: Array | None) -> MonteCarloResult:
        """Run shots using identical random perturbations for each case."""
        return run_monte_carlo(
            release,
            hoop,
            speed,
            angle,
            n_shots=1000,
            speed_sigma=0.08,
            angle_sigma_degrees=0.75,
            aim_sigma_degrees=0.5,
            seed=306,
            spin=spin,
        )

    no_spin_results = matched_trials(no_spin_speed, None)
    backspin_results = matched_trials(backspin_speed, backspin)

    conditions = ("No spin", "Backspin")
    results = (no_spin_results, backspin_results)
    statuses = (
        "CLEAN SWISH",
        "POSSIBLE RIM CONTACT",
        "MISS",
        "NO DESCENDING CROSSING",
    )

    clean_rates = np.array([
        np.mean(result.statuses == "CLEAN SWISH")
        for result in results
    ])

    print("\nBackspin Monte Carlo comparison:")
    print(f"Release position: {release}")
    print(f"Number of shots per condition: {len(no_spin_results.statuses)}")
    print(f"Backspin rate: {spin_rate:.1f} rev/s")
    print(f"No-spin optimized speed: {no_spin_speed:.4f} m/s")
    print(f"Backspin optimized speed: {backspin_speed:.4f} m/s")
    print(f"No-spin clean-swish rate: {clean_rates[0]:.1%}")
    print(f"Backspin clean-swish rate: {clean_rates[1]:.1%}")
    print(
        "Backspin minus no spin: "
        f"{100.0 * (clean_rates[1] - clean_rates[0]):+.1f} percentage points"
    )

    for condition, result in zip(conditions, results):
        print(f"\n{condition} outcomes:")
        for status in statuses:
            count = int(np.count_nonzero(result.statuses == status))
            print(f"  {status}: {count}")

    # Plot proportions of all classifications, not just clean swishes.
    fig, ax = plt.subplots(figsize=(9, 6))
    bottom = np.zeros(2)

    for status in statuses:
        proportions = np.array([
            np.mean(result.statuses == status)
            for result in results
        ])
        ax.bar(conditions, proportions, bottom=bottom, label=status)
        bottom += proportions

    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Fraction of simulated shots")
    ax.set_title("Effect of Backspin on Basketball Shot Outcomes")
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/monte_carlo_spin_comparison.png", dpi=200)
    plt.close(fig)
    print("\nSaved figure: figures/monte_carlo_spin_comparison.png")


if __name__ == "__main__":
    main()
