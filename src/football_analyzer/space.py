"""Find out which part of the pitch each team and each player controls.

The pitch is divided into squares of 1 meter. A square belongs to whoever would get there
first. If everyone stood still that would be the nearest player (a Voronoi diagram), but a
player who is already running needs time to turn around. So distances are measured from
where each player will be a moment from now, if they keep going.
"""

import cv2
import numpy as np

from football_analyzer.pitch import LENGTH, WIDTH

# How far ahead players are moved, in seconds: about the time it takes to react and turn.
REACTION_SECONDS = 0.7
# A square is contested if the nearest players of both teams are about as far from it: the
# difference is less than this, in meters.
CONTESTED = 2.0
# Only space this close to a player counts as theirs, in meters. Without a limit, a player
# at the edge of the picture would own half of an empty pitch.
NEARBY = 10.0

COLUMNS, ROWS = round(LENGTH), round(WIDTH)


def visible_squares(to_pitch: np.ndarray, frame_size: tuple[int, int]) -> np.ndarray:
    """Return which squares the camera shows, as rows along `y` and columns along `x`."""
    # Lay a fully white frame on the pitch. Where it lands is what the camera shows. The
    # half makes the middle of each square, and not its corner, the point that is checked.
    white = np.full((frame_size[1], frame_size[0]), 255, dtype=np.uint8)
    to_squares = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]]) @ to_pitch
    return cv2.warpPerspective(white, to_squares, (COLUMNS, ROWS)) > 127


def distances_to_squares(positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """Return how far each player is from each square, after moving on for a moment.

    `positions` and `velocities` have a row per player. The result is indexed by player,
    then `y`, then `x`.
    """
    places = positions + velocities * REACTION_SECONDS
    x = np.arange(COLUMNS) + 0.5 - places[:, 0, None, None]
    y = np.arange(ROWS)[:, None] + 0.5 - places[:, 1, None, None]
    return np.hypot(x, y)


def free_space(own: np.ndarray, opponents: np.ndarray, visible: np.ndarray) -> int:
    """Return how many square meters near a player they would reach before any opponent.

    `own` holds the player's distances to the squares, and `opponents` those of the other
    team. Teammates don't take space away. The most possible is about 314 (a full circle).
    """
    return int(np.count_nonzero(visible & (own <= NEARBY) & (own < opponents.min(axis=0))))


def controlled_squares(own: np.ndarray, opponents: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Return the visible squares that a team would clearly reach first."""
    return visible & (own.min(axis=0) + CONTESTED < opponents.min(axis=0))
