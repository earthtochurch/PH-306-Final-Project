"""Numerical optimization of basketball shooting conditions."""

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

from physics import DRAG_COEFFICIENT, equations

Array = NDArray[np.float64]


def rim_crossing(
    speed: float,
    release: Array,
    hoop: Array,
    angle: float,
) -> tuple[float, Array]:
    """
    Simulate a shot until it descends through hoop height.

    Parameters
    ----------
    speed : float
        Initial basketball speed in m/s.
    release : Array
        Initial ball position [x, y, z].
    hoop : Array
        Center of the hoop [x, y, z].
    angle : float
        Release elevation angle in radians.

    Returns
    -------
    tuple[float, Array]
        Crossing time and six-component state at hoop height.
    """
    horizontal = hoop[:2] - release[:2]
    distance = float(np.linalg.norm(horizontal))

    if distance <= 0.0:
        raise ValueError("Release must be horizontally away from hoop.")

    direction = horizontal / distance

    velocity = np.array([
        speed * np.cos(angle) * direction[0],
        speed * np.cos(angle) * direction[1],
        speed * np.sin(angle),
    ])

    initial_state = np.concatenate((release, velocity))

    # Use the existing gravity + drag physics engine
    def derivatives(t: float, state: Array) -> Array:
        return equations(t, state, DRAG_COEFFICIENT)

    # Detect the descending crossing of the hoop's height
    def hoop_event(t: float, state: Array) -> float:
        return float(state[2] - hoop[2])

    hoop_event.terminal = True
    hoop_event.direction = -1.0

    solution = solve_ivp(
        derivatives,
        (0.0, 5.0),
        initial_state,
        events=hoop_event,
        rtol=1e-9,
        atol=1e-11,
    )

    if not solution.success or len(solution.t_events[0]) == 0:
        raise RuntimeError("Ball did not descend through hoop height.")

    crossing_time = float(solution.t_events[0][0])
    crossing_state = solution.y_events[0][0]

    return crossing_time, crossing_state


def optimize_launch_speed(
    release: Array,
    hoop: Array,
    angle: float,
    ideal_speed: float,
) -> float:
    """
    Find the release speed that compensates for aerodynamic drag.

    Parameters
    ----------
    release : Array
        Initial basketball position.
    hoop : Array
        Target hoop center.
    angle : float
        Fixed elevation angle in radians.
    ideal_speed : float
        Gravity-only launch speed used as the initial lower bound.

    Returns
    -------
    float
        Optimized launch speed in m/s.
    """
    horizontal = hoop[:2] - release[:2]
    direction = horizontal / np.linalg.norm(horizontal)

    def horizontal_error(speed: float) -> float:
        _, state = rim_crossing(speed, release, hoop, angle)

        # Signed distance from the hoop along the shot direction
        return float(np.dot(state[:2] - hoop[:2], direction))

    lower = ideal_speed
    upper = 1.5 * ideal_speed

    # Brent's method requires opposite error signs
    if horizontal_error(lower) * horizontal_error(upper) > 0:
        raise ValueError("Launch-speed bracket does not contain a root.")

    result = root_scalar(
        horizontal_error,
        bracket=[lower, upper],
        method="brentq",
        xtol=1e-9,
    )

    if not result.converged:
        raise RuntimeError("Launch-speed optimization failed.")

    return float(result.root)
