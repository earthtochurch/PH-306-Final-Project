"""Physics engine for three-dimensional basketball trajectories."""

import numpy as np
from numpy.typing import NDArray

# Physical constants (SI units)
GRAVITY = 9.81  # m/s^2

Array = NDArray[np.float64]


def equations(t: float, state: Array) -> Array:
    """
    Calculate the derivatives of the basketball's state.

    Parameters
    ----------
    t : float
        Current simulation time in seconds.
    state : Array
        Position and velocity [x, y, z, vx, vy, vz].

    Returns
    -------
    Array
        Derivatives [vx, vy, vz, ax, ay, az].
    """
    x, y, z, vx, vy, vz = state

    # Acceleration due to gravity
    ax = 0.0
    ay = 0.0
    az = -GRAVITY

    return np.array([
        vx,
        vy,
        vz,
        ax,
        ay,
        az,
    ], dtype=np.float64)
