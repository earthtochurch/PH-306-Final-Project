"""Physics engine for three-dimensional basketball trajectories."""

import numpy as np
from typing import TypeAlias
from numpy.typing import NDArray

# Physical constants (SI units)
GRAVITY = 9.81
BALL_MASS = 0.624
BALL_RADIUS = 0.119
AIR_DENSITY = 1.225
DRAG_COEFFICIENT = 0.40

# Initial approximate Magnus lift-model coefficient
MAGNUS_LIFT_SLOPE = 0.5

# Basketball cross-sectional area
BALL_AREA = np.pi * BALL_RADIUS**2

Array: TypeAlias = NDArray[np.float64]


def equations(
    t: float,
    state: Array,
    drag_coefficient: float = 0.0,
    spin: Array | None = None,
) -> Array:
    """
    Calculate the derivatives of the basketball's state.

    Parameters
    ----------
    t : float
        Current simulation time in seconds.
    state : Array
        Position and velocity [x, y, z, vx, vy, vz].
    drag_coefficient : float
        Aerodynamic drag coefficient. Zero disables drag.
    spin : Array or None
        Angular velocity vector [wx, wy, wz] in rad/s.
        None disables the Magnus effect.

    Returns
    -------
    Array
        Derivatives [vx, vy, vz, ax, ay, az].
    """

    velocity = state[3:6]

    # Acceleration from gravity
    acceleration = np.array([
        0.0,
        0.0,
        -GRAVITY,
    ], dtype=np.float64)

    # Aerodynamic drag
    if drag_coefficient != 0.0:
        speed = float(np.linalg.norm(velocity))

        drag_acceleration = (
            -0.5
            * AIR_DENSITY
            * drag_coefficient
            * BALL_AREA
            / BALL_MASS
            * speed
            * velocity
        )

        acceleration += drag_acceleration

    # Magnus acceleration caused by ball rotation
    if spin is not None:
        magnus_acceleration = (
            0.5
            * AIR_DENSITY
            * BALL_AREA
            * MAGNUS_LIFT_SLOPE
            * BALL_RADIUS
            / BALL_MASS
            * np.cross(spin, velocity)
        )

        acceleration += magnus_acceleration

    # Return six derivatives for solve_ivp
    return np.concatenate((velocity, acceleration))
