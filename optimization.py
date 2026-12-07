"""Numerical optimization of basketball shooting conditions."""

import numpy as np
from typing import TypeAlias
from numpy.typing import NDArray
from scipy.integrate import (  # type: ignore[import-untyped, unused-ignore]
    solve_ivp,
)
from scipy.optimize import (  # type: ignore[import-untyped, unused-ignore]
    root,
    root_scalar,
)
from physics import DRAG_COEFFICIENT, equations

Array: TypeAlias = NDArray[np.float64]


def rim_crossing(
    speed: float,
    release: Array,
    hoop: Array,
    angle: float,
    spin: Array | None = None,
    aim_offset: float = 0.0,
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
    spin : Array or None
        Angular velocity vector [wx, wy, wz] in rad/s.
    aim_offset : float
        Horizontal aiming correction in radians.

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

    # Perpendicular horizontal direction
    sideways = np.array([-direction[1], direction[0]])

    # Rotate the horizontal aiming direction
    aim = (
        np.cos(aim_offset) * direction
        + np.sin(aim_offset) * sideways
    )

    # Construct initial velocity
    velocity = np.concatenate((
        speed * np.cos(angle) * aim,
        [speed * np.sin(angle)],
    ))

    initial_state = np.concatenate((release, velocity))

    # Include drag and optional spin
    def derivatives(t: float, state: Array) -> Array:
        return equations(t, state, DRAG_COEFFICIENT, spin)

    # Detect when the basketball crosses hoop height
    def hoop_event(t: float, state: Array) -> float:
        return float(state[2] - hoop[2])

    # These attributes MUST be outside hoop_event()
    # but inside rim_crossing().
    hoop_event.terminal = True  # type: ignore[attr-defined]
    hoop_event.direction = -1.0  # type: ignore[attr-defined]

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
    spin: Array | None = None,
) -> float:
    """
    Optimize launch speed for a fixed elevation and aim.

    Parameters
    ----------
    release : Array
        Initial ball position.
    hoop : Array
        Target hoop center.
    angle : float
        Fixed elevation angle in radians.
    ideal_speed : float
        Gravity-only speed used to establish the search bracket.
    spin : Array or None
        Angular velocity vector, or None for no spin.

    Returns
    -------
    float
        Optimized launch speed in m/s.
    """
    horizontal = hoop[:2] - release[:2]
    direction = horizontal / np.linalg.norm(horizontal)

    def horizontal_error(speed: float) -> float:
        _, state = rim_crossing(
            speed, release, hoop, angle, spin=spin
        )

        return float(
            np.dot(state[:2] - hoop[:2], direction)
        )

    # Use the gravity-only speed as the lower bound.
    # With drag and no spin, the required speed is higher.
    lower = ideal_speed
    upper = 1.5 * ideal_speed

    lower_error = horizontal_error(lower)
    upper_error = horizontal_error(upper)

    if lower_error * upper_error > 0.0:
        raise ValueError(
            "Launch-speed bracket does not contain a root."
        )

    result = root_scalar(
        horizontal_error,
        bracket=[lower, upper],
        method="brentq",
        xtol=1e-9,
    )

    if not result.converged:
        raise RuntimeError("Launch-speed optimization failed.")

    return float(result.root)


def optimize_spin_shot(
    release: Array,
    hoop: Array,
    angle: float,
    initial_speed: float,
    spin: Array,
) -> tuple[float, float]:
    """
    Optimize release speed and horizontal aim for a spinning shot.

    Parameters
    ----------
    release : Array
        Initial ball position.
    hoop : Array
        Target hoop center.
    angle : float
        Fixed elevation angle in radians.
    initial_speed : float
        Starting guess for release speed in m/s.
    spin : Array
        Angular velocity vector [wx, wy, wz] in rad/s.

    Returns
    -------
    tuple[float, float]
        Optimized release speed in m/s and horizontal
        aiming correction in radians.
    """
    horizontal = hoop[:2] - release[:2]
    direction = horizontal / np.linalg.norm(horizontal)

    # Direction perpendicular to the target direction
    sideways = np.array([-direction[1], direction[0]])

    def position_errors(parameters: Array) -> Array:
        speed = float(parameters[0])
        aim_offset = float(parameters[1])

        _, state = rim_crossing(
            speed,
            release,
            hoop,
            angle,
            spin=spin,
            aim_offset=aim_offset,
        )

        displacement = state[:2] - hoop[:2]

        # Error along the direction toward the hoop
        forward_error = np.dot(displacement, direction)

        # Error perpendicular to the shooting direction
        lateral_error = np.dot(displacement, sideways)

        return np.array([
            forward_error,
            lateral_error,
        ], dtype=np.float64)

    # Initial guess: no-spin optimized speed, no aim correction
    initial_guess = np.array([initial_speed, 0.0])

    # Solve two equations for speed and aiming angle
    result = root(
        position_errors,
        initial_guess,
        method="hybr",
        tol=1e-10,
    )

    if (
        not result.success
        or result.x[0] <= 0.0
        or np.linalg.norm(position_errors(result.x)) > 1e-5
    ):
        raise RuntimeError("Spin optimization failed.")

    return float(result.x[0]), float(result.x[1])
