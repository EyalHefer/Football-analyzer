"""Tell the two teams apart by shirt color."""

from collections.abc import Sequence
from enum import Enum

import cv2
import numpy as np


class Team(Enum):
    A = "A"
    B = "B"


# Grass, as (hue, saturation, value) limits in OpenCV's ranges (hue goes up to 179).
GRASS_LOW = (30, 50, 30)
GRASS_HIGH = (90, 255, 255)


def shirt_color(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    """Return the typical shirt color in Lab, or None if the box holds no usable pixels.

    Lab is a color space where the distance between two colors is close to how
    different they look, which is what the grouping below relies on.
    """
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    rows = slice(max(round(top + 0.15 * height), 0), max(round(top + 0.5 * height), 0))
    columns = slice(max(round(left + 0.25 * width), 0), max(round(right - 0.25 * width), 0))
    torso = frame[rows, columns]
    if torso.size == 0:
        return None

    grass = cv2.inRange(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV), GRASS_LOW, GRASS_HIGH) > 0
    pixels = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB)[~grass]
    if len(pixels) == 0:
        return None
    return np.median(pixels, axis=0).astype(np.float32)


def split_into_teams(color_by_player: dict[int, np.ndarray]) -> dict[int, Team]:
    """Split players, given as id and shirt color, into two groups of similar color.

    This is k-means: start from two group centers, put each player in the group with the
    nearer center, move each center to the average of its group, and repeat.
    """
    if len(color_by_player) < 2:
        return {}
    ids = sorted(color_by_player)
    colors = np.stack([color_by_player[player] for player in ids])
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    cv2.setRNGSeed(0)  # the starting centers are random; this makes every run the same
    _, labels, _ = cv2.kmeans(colors, 2, np.empty(0), criteria, 10, cv2.KMEANS_PP_CENTERS)

    # Which group k-means calls 0 is arbitrary, so team A is always the lowest id's team.
    first = labels[0, 0]
    return {
        player: Team.A if label == first else Team.B
        for player, label in zip(ids, labels[:, 0], strict=True)
    }


def median_color(colors: Sequence[np.ndarray]) -> np.ndarray:
    return np.median(np.stack(colors), axis=0).astype(np.float32)


def to_hex(lab_color: np.ndarray) -> str:
    """Convert a Lab color to the "#rrggbb" form used on the web."""
    pixel = np.round(lab_color).astype(np.uint8).reshape(1, 1, 3)
    red, green, blue = cv2.cvtColor(pixel, cv2.COLOR_LAB2RGB)[0, 0]
    return f"#{red:02x}{green:02x}{blue:02x}"
