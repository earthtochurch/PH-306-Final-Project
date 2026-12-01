"""Physics engine for three-dimensional basketball trajectories."""

import numpy as np
from numpy.typing import NDArray

# Physical constants (SI units)
GRAVITY = 9.81
BALL_MASS = 0.624
BALL_RADIUS = 0.119
AIR_DENSITY = 1.225
DRAG_COEFFICIENT = 0.40

# Cross-sectional area of the basketball
BALL_AREA = np.pi * BALL_RADIUS**2

Array = NDArray[np.float64]


def equations(
    t: float,
    state: Array,
    drag_coefficient: float = 0.0,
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

    Returns
    -------
    Array
        Derivatives [vx, vy, vz, ax, ay, az].
    """
    # Extract the velocity components
    velocity = state[3:6]

    # Acceleration due to gravity
    acceleration = np.array([
        0.0,
        0.0,
        -GRAVITY,
    ], dtype=np.float64)

    # Calculate aerodynamic drag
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

    # Return all six state derivatives
    return np.concatenate((velocity, acceleration))
