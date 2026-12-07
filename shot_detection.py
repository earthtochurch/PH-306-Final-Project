"""Detect clean basketball shots using ball and rim geometry."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import (  # type: ignore[import-untyped]
    brentq,
    minimize_scalar,
)

from court import RIM_RADIUS
from physics import BALL_RADIUS

Array: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class ShotResult:
    """Store the result of a basketball shot."""

    status: str
    crossing_time: float | None
    center_offset: float | None
    minimum_clearance: float


def evaluate_shot(
    state_at: Callable[[Array], Array],
    hoop: Array,
    start_time: float,
    end_time: float,
) -> ShotResult:
    """
    Classify a simulated basketball trajectory.

    Parameters
    ----------
    state_at : Callable[[Array], Array]
        Continuous ODE solution evaluated at requested times.
    hoop : Array
        Hoop center position [x, y, z].
    start_time : float
        Beginning of the trajectory in seconds.
    end_time : float
        End of the trajectory in seconds.

    Returns
    -------
    ShotResult
        Shot status, crossing time, horizontal offset,
        and minimum clearance from the idealized rim.
    """
    if end_time <= start_time:
        raise ValueError("End time must exceed start time.")

    # Sample the continuous trajectory
    times = np.linspace(start_time, end_time, 1201)
    states = state_at(times)

    # Vertical distance from rim height
    heights = states[2] - hoop[2]

    # Find descending crossings of the rim-height plane
    crossings = np.flatnonzero(
        (heights[:-1] >= 0.0)
        & (heights[1:] < 0.0)
    )

    # Horizontal distance from the hoop center
    radial_distance = np.linalg.norm(
        states[:2] - hoop[:2, None],
        axis=0,
    )

    # Distance from ball center to the ideal circular rim
    ring_distance = np.hypot(
        radial_distance - RIM_RADIUS,
        heights,
    )

    # Find the closest sampled approach to the rim
    index = int(np.argmin(ring_distance))

    # Refine the closest approach using continuous interpolation
    lower_index = max(0, index - 1)
    upper_index = min(len(times) - 1, index + 1)

    def distance_to_rim(t: float) -> float:
        state = state_at(np.array([t]))[:, 0]

        radius = float(
            np.linalg.norm(state[:2] - hoop[:2])
        )

        return float(
            np.hypot(
                radius - RIM_RADIUS,
                state[2] - hoop[2],
            )
        )

    minimum = minimize_scalar(
        distance_to_rim,
        bounds=(times[lower_index], times[upper_index]),
        method="bounded",
        options={"xatol": 1e-11},
    )

    # Clearance between the basketball surface and rim
    minimum_clearance = (
        min(float(ring_distance[index]), float(minimum.fun))
        - BALL_RADIUS
    )

    if len(crossings) == 0:
        status = (
            "POSSIBLE RIM CONTACT"
            if minimum_clearance <= 0.0
            else "NO DESCENDING CROSSING"
        )

        return ShotResult(status, None, None, minimum_clearance)

    # Refine the first descending rim-height crossing
    index = int(crossings[0])

    crossing_time = float(
        brentq(
            lambda t: float(
                state_at(np.array([t]))[2, 0] - hoop[2]
            ),
            float(times[index]),
            float(times[index + 1]),
        )
    )

    crossing_state = state_at(
        np.array([crossing_time])
    )[:, 0]

    center_offset = float(
        np.linalg.norm(crossing_state[:2] - hoop[:2])
    )

    # The ball must fit within the inner rim boundary
    allowed_offset = RIM_RADIUS - BALL_RADIUS

    if minimum_clearance <= 0.0:
        status = "POSSIBLE RIM CONTACT"
    elif center_offset <= allowed_offset:
        status = "CLEAN SWISH"
    else:
        status = "MISS"

    return ShotResult(
        status,
        crossing_time,
        center_offset,
        minimum_clearance,
    )
