# PH 306 Final Project: NBA Shot Analysis

## Overview

This project simulates three-dimensional basketball trajectories using computational physics. The model incorporates gravity, aerodynamic drag, and the Magnus effect caused by basketball spin.

SciPy is used for numerical integration and launch-condition optimization. Monte Carlo simulations investigate how release errors affect shooting accuracy, while NBA court geometry allows shots to be simulated from different locations.

## Installation and Running

Install dependencies using:

`python -m pip install -r requirements.txt`

Run the default simulation using:

`python project.py`

The default program runs without user input, prints numerical results, and saves trajectory figures.

Additional analyses can be executed separately:

- `python court.py` — NBA court geometry
- `python monte_carlo.py` — shooting consistency analysis
- `python spin_comparison.py` — backspin comparison
- `python heat_map.py` — court-wide shooting-probability analysis

The project targets Python 3.14. Local development and testing were performed using Python 3.11.9.

## Parameters and Assumptions

The simulation uses the following parameters:

| Parameter | Value |
|---|---|
| Gravity | 9.81 m/s² |
| Basketball mass | 0.624 kg |
| Basketball radius | 0.119 m |
| Air density | 1.225 kg/m³ |
| Drag coefficient | 0.40 |
| Hoop height | 3.048 m |
| Hoop radius | 0.2286 m |
| Default release height | 2.10 m |
| Default launch angle | 50° |

The basketball is modeled using Newton's laws of motion. Drag is modeled as proportional to the square of velocity, and the Magnus effect is approximated using a simplified lift model.

The model assumes constant gravity, air density, drag coefficient, and angular velocity during flight.

Shot detection accounts for ball size and idealized hoop geometry. Detailed rim collisions and rebounds are not simulated.

Monte Carlo release errors are sampled from normal distributions with fixed random seeds. The model does not use measured NBA player shooting statistics.

## Validation

The gravity-only numerical trajectory is compared with the analytical projectile-motion solution.

For the default three-point shot from `(0, -8, 2.10)` meters, the simulation produces:

- Gravity-only launch speed: 9.4069 m/s
- Time to hoop: 1.3231 s
- Numerical position error: 2.512 × 10⁻¹⁵ m

The extremely small numerical error demonstrates agreement between the numerical integration and analytical solution.

Additional validation includes checking optimized hoop crossings and testing shot detection with accurate and deliberately inaccurate release conditions.

This analytical verification validates the gravity-only implementation, not the experimental accuracy of the aerodynamic model.

## Outputs

The simulation saves results in the `figures/` directory.

Main simulation outputs:

- `figures/trajectory_optimized_comparison.png`
- `figures/trajectory_spin_comparison.png`

Additional analysis outputs:

- `figures/nba_half_court.png`
- `figures/monte_carlo_outcomes.png`
- `figures/monte_carlo_spin_comparison.png`
- `figures/shooting_probability_fixed50.png`
- `figures/shooting_probability_heatmap.png`
- `figures/shooting_launch_angle_heatmap.png`
- `figures/shooting_probability_grid.csv`

The figures illustrate simulated basketball trajectories, spin effects, release-angle optimization, and estimated clean-swish probabilities across the court.

## Sources

- National Basketball Association. Official Rules: Court Dimensions and Equipment. https://official.nba.com/rule-no-1-court-dimensions-equipment/
- SciPy Developers. SciPy Documentation. https://docs.scipy.org/doc/scipy/
- NumPy Developers. NumPy Documentation. https://numpy.org/doc/stable/
- Matplotlib Development Team. Matplotlib Documentation. https://matplotlib.org/stable/

The numerical simulations and analysis code were developed for this PH 306 final project.
