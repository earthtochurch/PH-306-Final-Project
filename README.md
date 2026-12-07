PH 306 Final Project: NBA Shot Analysis

Overview

This project is a three-dimensional basketball physics simulation and shooting analysis tool developed for PH 306: Computational Physics.

The program models basketball trajectories using Newton's laws of motion, including gravity, aerodynamic drag, and the Magnus force associated with ball spin. Numerical methods are used to simulate trajectories and optimize basketball release conditions.

The project also examines shooting consistency through Monte Carlo simulations, where small random variations in release speed, elevation angle, and horizontal aiming direction are introduced.

The main computational methods include:

Numerical integration of ordinary differential equations using SciPy's solve_ivp.

Numerical root-finding to optimize launch speed and aiming direction.

Monte Carlo simulations to estimate clean-swish probabilities.

Numerical comparison of different shooting conditions and court locations.

Three-dimensional trajectory visualization and NBA court heat maps.

The project is a physics-based simulation, not a prediction of actual NBA player shooting percentages.

Installation and Running

The project uses Python and the scientific computing packages listed in requirements.txt.

The assignment targets Python 3.14. The code has been run locally using Python 3.11.9.

Install the required dependencies:

python -m pip install -r requirements.txt

Run the default basketball simulation:

python project.py

This executes the primary physics simulation without requiring user input. It calculates launch conditions, compares trajectories with and without drag and spin, performs numerical verification, and saves figures in the figures/ directory.

Additional analyses can be run independently:

python court.py
python monte_carlo.py
python spin_comparison.py
python heat_map.py

The court, Monte Carlo, backspin comparison, and heat-map scripts generate additional figures and numerical results. They are separate from the default execution of project.py.

Parameters and Assumptions

The basketball is modeled as a sphere moving through three-dimensional space.

The equation of motion is

\mathbf F_g+\mathbf F_D+\mathbf F_M
]

where the forces represent gravity, aerodynamic drag, and the Magnus effect.

The model uses the following physical parameters:

Parameter

Value

Gravitational acceleration

9.81 m/s²

Basketball mass

0.624 kg

Basketball radius

0.119 m

Air density

1.225 kg/m³

Drag coefficient

0.40

Hoop height

3.048 m

Hoop inside radius

0.2286 m

Default release height

2.10 m

Default elevation angle

50°

Example spin rate

2 revolutions per second

The initial conditions and shooting location can be modified in the source code.

The simulation assumes constant gravitational acceleration, constant air density, a fixed drag coefficient, and constant basketball angular velocity during flight.

The Magnus effect is represented using a simplified lift model. Its coefficient is an illustrative approximation rather than an experimentally calibrated basketball-specific value.

Shot detection uses the basketball's radius and idealized hoop geometry to classify clean swishes, misses, and possible rim contacts. Detailed collisions with the rim and backboard are not simulated, so rim contacts are treated as unresolved outcomes.

Monte Carlo simulations use normally distributed release errors. The standard deviations are assumed values, not measurements of NBA player performance. Fixed random seeds are used for reproducibility.

The heat-map analysis also investigates how optimizing the launch elevation angle changes estimated clean-swish probabilities across different court positions.

Validation

The primary numerical verification compares the gravity-only trajectory calculated by SciPy's ODE solver against the analytical projectile-motion solution.

For the example three-point shot, the basketball is released from (0, -8, 2.10) meters at a 50° elevation angle.

The analytical calculation gives the required gravity-only launch speed and the expected basketball position at the hoop.

The numerical ODE solution is evaluated at the analytical hoop-crossing time, and the Euclidean difference between the numerical and analytical positions is calculated.

An example result is:

Launch speed: 9.4069 m/s
Time to hoop: 1.3231 s
Numerical error: 2.512e-15 m

The extremely small error demonstrates agreement between the numerical integration and the analytical solution for the gravity-only case.

Additional checks include verifying that optimized trajectories reach the hoop center, testing shot detection with accurate and deliberately inaccurate releases, and comparing simulated trajectories under different aerodynamic conditions.

The analytical comparison validates the gravity-only implementation. It does not independently establish the real-world accuracy of the aerodynamic or spin models.

Outputs

The project saves figures and numerical results using relative paths in the figures/ directory.

The main simulation generates:

figures/trajectory_optimized_comparison.png — comparison of gravity-only, drag, and optimized trajectories.

figures/trajectory_spin_comparison.png — comparison of trajectories without spin, with backspin, and with sidespin.

Additional scripts generate:

figures/nba_half_court.png — NBA half-court geometry.

figures/monte_carlo_outcomes.png — Monte Carlo shooting outcomes.

figures/monte_carlo_spin_comparison.png — shooting outcome comparison with and without backspin.

figures/shooting_probability_fixed50.png — clean-swish probabilities using a fixed 50° launch angle.

figures/shooting_probability_heatmap.png — clean-swish probabilities with launch angles selected for individual court positions.

figures/shooting_launch_angle_heatmap.png — selected launch angles across the court.

figures/shooting_probability_grid.csv — numerical results used to construct the court heat maps.

The simulation prints numerical results, including launch speeds, trajectory differences, optimized shooting conditions, and shot classifications.

Sources

National Basketball Association. Official Rules: Court Dimensions and Equipment. https://official.nba.com/rule-no-1-court-dimensions-equipment/

SciPy Developers. scipy.integrate.solve_ivp Documentation. https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html

SciPy Developers. scipy.optimize.root_scalar Documentation. https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.root_scalar.html

SciPy Developers. scipy.optimize.root Documentation. https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.root.html

NumPy Developers. NumPy Documentation. https://numpy.org/doc/stable/

Matplotlib Development Team. Matplotlib Documentation. https://matplotlib.org/stable/

The simulation implementation, numerical experiments, and generated figures are part of this PH 306 final project.