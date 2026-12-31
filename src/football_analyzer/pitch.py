"""Find known points of the pitch, such as the corners of the penalty area, in a frame.

We know where these points are on a real pitch, in meters. Finding the same points in the
picture is what lets us convert any position on the grass from pixels to meters.
"""

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from football_analyzer.tracking import load_yolo

# Sizes in meters. The length and width differ between stadiums, and these are the usual
# ones in professional football. All the other sizes are fixed by the laws of the game.
LENGTH = 105.0
WIDTH = 68.0
PENALTY_AREA_LENGTH = 16.5
PENALTY_AREA_WIDTH = 40.32
GOAL_AREA_LENGTH = 5.5
GOAL_AREA_WIDTH = 18.32
PENALTY_SPOT_DISTANCE = 11.0
CIRCLE_RADIUS = 9.15


def _pitch_points() -> list[tuple[float, float]]:
    """List the points in the order the model reports them.

    `x` runs along the pitch from the left goal line, and `y` runs across it from the far
    touchline towards the camera. The order comes from sports/configs/soccer.py in
    github.com/roboflow/sports.
    """
    middle = WIDTH / 2
    penalty_far, penalty_near = middle - PENALTY_AREA_WIDTH / 2, middle + PENALTY_AREA_WIDTH / 2
    goal_far, goal_near = middle - GOAL_AREA_WIDTH / 2, middle + GOAL_AREA_WIDTH / 2

    goal_line = [(0.0, y) for y in (0.0, penalty_far, goal_far, goal_near, penalty_near, WIDTH)]
    goal_area = [(GOAL_AREA_LENGTH, goal_far), (GOAL_AREA_LENGTH, goal_near)]
    penalty_spot = [(PENALTY_SPOT_DISTANCE, middle)]
    # Where the arc in front of the penalty area meets its line (Pythagoras).
    half_arc = sqrt(CIRCLE_RADIUS**2 - (PENALTY_AREA_LENGTH - PENALTY_SPOT_DISTANCE) ** 2)
    penalty_area = [
        (PENALTY_AREA_LENGTH, y)
        for y in (penalty_far, middle - half_arc, middle + half_arc, penalty_near)
    ]
    halfway_line = [
        (LENGTH / 2, y) for y in (0.0, middle - CIRCLE_RADIUS, middle + CIRCLE_RADIUS, WIDTH)
    ]
    circle_sides = [(LENGTH / 2 - CIRCLE_RADIUS, middle), (LENGTH / 2 + CIRCLE_RADIUS, middle)]

    def on_right_side(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(LENGTH - x, y) for x, y in points]

    return [
        *goal_line,
        *goal_area,
        *penalty_spot,
        *penalty_area,
        *halfway_line,
        *on_right_side(penalty_area),
        *on_right_side(penalty_spot),
        *on_right_side(goal_area),
        *on_right_side(goal_line),
        *circle_sides,
    ]


PITCH_POINTS = _pitch_points()


@dataclass(frozen=True)
class PitchPoint:
    """A known point that was found in a frame.

    `index` is its place in `PITCH_POINTS`. `x` and `y` are where it was seen, in pixels.
    """

    index: int
    x: float
    y: float
    confidence: float


class PitchDetector(Protocol):
    """Anything that finds pitch points in a frame. Tests use a fake one."""

    def detect(self, frame: np.ndarray) -> list[PitchPoint]: ...


class YoloPitchDetector:
    """A YOLO "pose" model: instead of boxes, it finds a fixed list of points.

    Such models are usually trained on the joints of a body. This one was trained on the
    pitch. It always answers with all the points, and gives a low confidence to those
    that can't be seen, so those are dropped here.
    """

    def __init__(
        self,
        weights: Path,
        device: str | None = None,
        image_size: int = 640,
        min_confidence: float = 0.5,
    ) -> None:
        self._model = load_yolo(weights)
        self._device = device
        self._image_size = image_size
        self._min_confidence = min_confidence

    def detect(self, frame: np.ndarray) -> list[PitchPoint]:
        result = self._model.predict(
            frame, imgsz=self._image_size, device=self._device, verbose=False
        )[0]
        if result.keypoints is None or len(result.keypoints) == 0:
            return []
        # Rows of (x, y, confidence). The first pitch is the one the model is most sure of.
        rows = result.keypoints.data[0].tolist()
        if len(rows) != len(PITCH_POINTS):
            raise ValueError(f"expected {len(PITCH_POINTS)} pitch points, got {len(rows)}")
        return [
            PitchPoint(index, x, y, confidence)
            for index, (x, y, confidence) in enumerate(rows)
            if confidence >= self._min_confidence
        ]


# When the points disagree with each other by more than this, in meters, the frame is
# reported as unknown instead of guessing.
MAX_TYPICAL_ERROR = 1.5


def find_homography(points: list[PitchPoint]) -> np.ndarray | None:
    """Find the conversion from pixels in this frame to meters on the pitch.

    A homography is a 3x3 table of numbers that converts between two views of the same flat
    surface: here, the grass as the camera sees it and as seen from above. Four points are
    enough to calculate it. With more, this finds the one that fits all of them best.
    """
    if len(points) < 4:
        return None
    seen = np.array([(point.x, point.y) for point in points])
    real = np.array([PITCH_POINTS[point.index] for point in points])
    homography, _ = cv2.findHomography(seen, real)
    if homography is None:
        return None
    errors = np.linalg.norm(convert(homography, seen) - real, axis=1)
    return homography if np.median(errors) <= MAX_TYPICAL_ERROR else None


def convert(homography: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Convert rows of (x, y), from pixels to meters or back, depending on the homography.

    Only correct for things on the grass.
    """
    points = rows.astype(float).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, homography).reshape(-1, 2)
