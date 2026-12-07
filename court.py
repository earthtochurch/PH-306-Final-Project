"""NBA basketball court geometry and shooting locations."""
# mypy: disable-error-code="import-untyped"

from pathlib import Path

from typing import TypeAlias
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from numpy.typing import NDArray
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

Array: TypeAlias = NDArray[np.float64]

# Convert feet to meters
FT_TO_M = 0.3048

# Regulation NBA court dimensions (meters)
COURT_LENGTH = 94.0 * FT_TO_M
COURT_WIDTH = 50.0 * FT_TO_M
HOOP_HEIGHT = 10.0 * FT_TO_M
RIM_RADIUS = 0.75 * FT_TO_M

# Distance from baseline to hoop center
HOOP_BASELINE_DISTANCE = 5.25 * FT_TO_M

# Coordinate limits for the target half-court
X_MIN = -COURT_WIDTH / 2.0
X_MAX = COURT_WIDTH / 2.0
Y_MIN = -(COURT_LENGTH / 2.0 - HOOP_BASELINE_DISTANCE)
Y_MAX = HOOP_BASELINE_DISTANCE

# Three-point line dimensions
THREE_POINT_RADIUS = 23.75 * FT_TO_M
CORNER_THREE_X = 22.0 * FT_TO_M

# Intersection of the three-point arc and corner lines
ARC_END_Y = -np.sqrt(
    THREE_POINT_RADIUS**2 - CORNER_THREE_X**2
)

# Free-throw lane dimensions
LANE_HALF_WIDTH = 8.0 * FT_TO_M
FREE_THROW_Y = -(19.0 - 5.25) * FT_TO_M

# Backboard face position
BACKBOARD_Y = 1.25 * FT_TO_M
BACKBOARD_HALF_WIDTH = 3.0 * FT_TO_M

# Hoop center in three dimensions
HOOP_POSITION = np.array(
    [0.0, 0.0, HOOP_HEIGHT],
    dtype=np.float64,
)


def release_position(
    x: float,
    y: float,
    height: float = 2.10,
) -> Array:
    """
    Create a basketball release position on the half-court.

    Parameters
    ----------
    x : float
        Horizontal court position in meters.
    y : float
        Longitudinal court position in meters.
    height : float
        Basketball release height in meters.

    Returns
    -------
    Array
        Three-dimensional release position [x, y, z].

    Raises
    ------
    ValueError
        If the position is outside the half-court
        or the release height is invalid.
    """
    if not (X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX):
        raise ValueError("Shooting position is outside the half-court.")

    if height <= 0.0:
        raise ValueError("Release height must be positive.")

    return np.array([x, y, height], dtype=np.float64)


def shot_distance(position: Array) -> float:
    """
    Calculate horizontal distance to the hoop center.

    Parameters
    ----------
    position : Array
        Basketball release position [x, y, z].

    Returns
    -------
    float
        Horizontal distance to the hoop in meters.
    """
    return float(
        np.linalg.norm(position[:2] - HOOP_POSITION[:2])
    )


def is_three_pointer(position: Array) -> bool:
    """
    Determine whether a release location is beyond the 3-point line.

    Parameters
    ----------
    position : Array
        Basketball release position [x, y, z].

    Returns
    -------
    bool
        True if the location is beyond the three-point line.
    """
    x = float(position[0])
    y = float(position[1])

    # Corner sections use straight boundary lines
    if y >= ARC_END_Y:
        return abs(x) > CORNER_THREE_X

    # Above the corners, use the circular arc
    return shot_distance(position) > THREE_POINT_RADIUS


def plot_half_court(ax: Axes) -> None:
    """
    Draw a top-down view of the target NBA half-court.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes on which to draw the court.

    Returns
    -------
    None
        Draws the court directly on the supplied axes.
    """
    # Court boundary
    boundary_x = [X_MIN, X_MAX, X_MAX, X_MIN, X_MIN]
    boundary_y = [Y_MIN, Y_MIN, Y_MAX, Y_MAX, Y_MIN]

    ax.plot(boundary_x, boundary_y, color="black")

    # Free-throw lane
    lane_x = [
        -LANE_HALF_WIDTH,
        LANE_HALF_WIDTH,
        LANE_HALF_WIDTH,
        -LANE_HALF_WIDTH,
        -LANE_HALF_WIDTH,
    ]

    lane_y = [
        Y_MAX,
        Y_MAX,
        FREE_THROW_Y,
        FREE_THROW_Y,
        Y_MAX,
    ]

    ax.plot(lane_x, lane_y, color="black")

    # Free-throw circle
    theta = np.linspace(0.0, 2.0 * np.pi, 200)
    ft_radius = 6.0 * FT_TO_M

    ax.plot(
        ft_radius * np.cos(theta),
        FREE_THROW_Y + ft_radius * np.sin(theta),
        color="black",
    )

    # Three-point circular arc
    arc_angle = np.arcsin(
        CORNER_THREE_X / THREE_POINT_RADIUS
    )

    angles = np.linspace(-arc_angle, arc_angle, 200)

    arc_x = THREE_POINT_RADIUS * np.sin(angles)
    arc_y = -THREE_POINT_RADIUS * np.cos(angles)

    ax.plot(arc_x, arc_y, color="black")

    # Straight corner three-point lines
    for side in (-1.0, 1.0):
        ax.plot(
            [side * CORNER_THREE_X] * 2,
            [Y_MAX, ARC_END_Y],
            color="black",
        )

    # Backboard
    ax.plot(
        [-BACKBOARD_HALF_WIDTH, BACKBOARD_HALF_WIDTH],
        [BACKBOARD_Y, BACKBOARD_Y],
        color="black",
        linewidth=2,
    )

    # Hoop
    ax.plot(
        RIM_RADIUS * np.cos(theta),
        RIM_RADIUS * np.sin(theta),
        color="darkorange",
        linewidth=3,
    )

    ax.set_aspect("equal")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title("NBA Half-Court Geometry")
    ax.grid(alpha=0.2)


def plot_court_3d(ax: Axes3D) -> None:
    """
    Draw an NBA half-court in three-dimensional space.

    Parameters
    ----------
    ax : Axes3D
        Three-dimensional Matplotlib axes.

    Returns
    -------
    None
        Draws the court directly on the supplied axes.
    """
    # Create the basketball court floor
    corners = [[
        (X_MIN, Y_MIN, 0.0),
        (X_MAX, Y_MIN, 0.0),
        (X_MAX, Y_MAX, 0.0),
        (X_MIN, Y_MAX, 0.0),
    ]]

    floor = Poly3DCollection(
        corners,
        facecolor="tan",
        alpha=0.20,
    )

    ax.add_collection3d(floor)

    # Helper for drawing court lines at floor height
    def floor_line(x: Array, y: Array) -> None:
        ax.plot(
            x,
            y,
            np.zeros_like(x),
            color="black",
            linewidth=1.5,
        )

    # Court boundary
    boundary_x = np.array([
        X_MIN, X_MAX, X_MAX, X_MIN, X_MIN
    ])
    boundary_y = np.array([
        Y_MIN, Y_MIN, Y_MAX, Y_MAX, Y_MIN
    ])

    floor_line(boundary_x, boundary_y)

    # Free-throw lane
    lane_x = np.array([
        -LANE_HALF_WIDTH,
        LANE_HALF_WIDTH,
        LANE_HALF_WIDTH,
        -LANE_HALF_WIDTH,
        -LANE_HALF_WIDTH,
    ])

    lane_y = np.array([
        Y_MAX,
        Y_MAX,
        FREE_THROW_Y,
        FREE_THROW_Y,
        Y_MAX,
    ])

    floor_line(lane_x, lane_y)

    # Free-throw circle
    theta = np.linspace(0.0, 2.0 * np.pi, 200)
    ft_radius = 6.0 * FT_TO_M

    floor_line(
        ft_radius * np.cos(theta),
        FREE_THROW_Y + ft_radius * np.sin(theta),
    )

    # Three-point arc
    arc_angle = np.arcsin(
        CORNER_THREE_X / THREE_POINT_RADIUS
    )

    angles = np.linspace(-arc_angle, arc_angle, 200)

    floor_line(
        THREE_POINT_RADIUS * np.sin(angles),
        -THREE_POINT_RADIUS * np.cos(angles),
    )

    # Straight corner three-point lines
    for side in (-1.0, 1.0):
        floor_line(
            np.full(2, side * CORNER_THREE_X),
            np.array([Y_MAX, ARC_END_Y]),
        )

    # Draw the backboard as a vertical rectangle
    board_bottom = HOOP_HEIGHT - 1.0 * FT_TO_M
    board_top = board_bottom + 3.5 * FT_TO_M

    board_x = [
        -BACKBOARD_HALF_WIDTH,
        BACKBOARD_HALF_WIDTH,
        BACKBOARD_HALF_WIDTH,
        -BACKBOARD_HALF_WIDTH,
        -BACKBOARD_HALF_WIDTH,
    ]

    board_z = [
        board_bottom,
        board_bottom,
        board_top,
        board_top,
        board_bottom,
    ]

    ax.plot(
        board_x,
        [BACKBOARD_Y] * 5,
        board_z,
        color="dimgray",
        linewidth=2.5,
    )

    # Set court dimensions and 3D camera
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_zlim(0.0, 5.0)

    ax.set_box_aspect((
        COURT_WIDTH,
        Y_MAX - Y_MIN,
        5.0,
    ))

    ax.view_init(elev=25, azim=-65)


if __name__ == "__main__":
    # Use our existing example shooting position
    release = release_position(-3.0, -6.0, 2.10)

    print(f"Release position: {release}")
    print(f"Hoop position: {HOOP_POSITION}")
    print(f"Shot distance: {shot_distance(release):.3f} m")
    print(f"Three-pointer: {is_three_pointer(release)}")

    # Test additional shooting positions
    print("\nAdditional shooting position tests:")

    # Free throw
    free_throw = release_position(0.0, -4.191)
    print(f"Free throw distance: {shot_distance(free_throw):.3f} m")
    print(f"Free throw is a three-pointer: {is_three_pointer(free_throw)}")

    # Above-the-break three-pointer
    top_three = release_position(0.0, -8.0)
    print(f"\nTop three distance: {shot_distance(top_three):.3f} m")
    print(f"Top three is a three-pointer: {is_three_pointer(top_three)}")

    # Corner three-pointer
    corner_three = release_position(7.0, -2.0)
    print(f"\nCorner three distance: {shot_distance(corner_three):.3f} m")
    print(f"Corner three is a three-pointer: {is_three_pointer(corner_three)}")

    # Generate a court visualization
    fig, ax = plt.subplots(figsize=(8, 10))

    plot_half_court(ax)

    ax.scatter(
        release[0],
        release[1],
        color="royalblue",
        s=80,
        label="Example shooting location",
        zorder=5,
    )

    # Plot additional shooting positions
    ax.scatter(
        free_throw[0],
        free_throw[1],
        color="green",
        s=80,
        label="Free throw",
        zorder=5,
    )

    ax.scatter(
        top_three[0],
        top_three[1],
        color="red",
        s=80,
        label="Top three-pointer",
        zorder=5,
    )

    ax.scatter(
        corner_three[0],
        corner_three[1],
        color="purple",
        s=80,
        label="Corner three-pointer",
        zorder=5,
    )

    ax.legend()
    fig.tight_layout()

    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/nba_half_court.png", dpi=200)

    plt.close(fig)

    print("Saved figure: figures/nba_half_court.png")
