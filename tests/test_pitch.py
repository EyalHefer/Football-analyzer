import cv2
import numpy as np
import pytest

from football_analyzer.pitch import (
    LENGTH,
    PITCH_POINTS,
    WIDTH,
    PitchPoint,
    find_homography,
    to_meters,
)

# A camera beside the pitch: far things are higher in the picture and closer together.
CAMERA = cv2.getPerspectiveTransform(
    np.array([(0, 0), (LENGTH, 0), (LENGTH, WIDTH), (0, WIDTH)], dtype=np.float32),
    np.array([(400, 300), (1500, 300), (2400, 1000), (-500, 1000)], dtype=np.float32),
)


def as_seen(*indexes: int) -> list[PitchPoint]:
    pixels = to_meters(CAMERA, np.array([PITCH_POINTS[i] for i in indexes], dtype=float))
    return [PitchPoint(i, x, y, 0.9) for i, (x, y) in zip(indexes, pixels, strict=True)]


def test_there_are_32_different_points_and_all_are_on_the_pitch():
    assert len(set(PITCH_POINTS)) == 32
    assert all(0 <= x <= LENGTH and 0 <= y <= WIDTH for x, y in PITCH_POINTS)


# The model identifies points only by their place in the list, so the order matters.
@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (0, (0, 0)),  # far left corner
        (5, (0, 68)),  # near left corner
        (8, (11, 34)),  # left penalty spot
        (9, (16.5, 13.84)),  # left penalty area, far corner
        (10, (16.5, 26.69)),  # left penalty area, far end of the arc
        (13, (52.5, 0)),  # halfway line, far end
        (15, (52.5, 43.15)),  # halfway line, near side of the circle
        (17, (88.5, 13.84)),  # right penalty area, far corner
        (21, (94, 34)),  # right penalty spot
        (24, (105, 0)),  # far right corner
        (29, (105, 68)),  # near right corner
        (30, (43.35, 34)),  # left side of the circle
    ],
)
def test_points_are_in_the_order_the_model_uses(index: int, expected: tuple[float, float]):
    assert PITCH_POINTS[index] == pytest.approx(expected, abs=0.01)


def test_pixels_are_converted_to_meters():
    homography = find_homography(as_seen(0, 9, 13, 15, 16, 30))
    assert homography is not None
    pixel = to_meters(CAMERA, np.array([[70.0, 50.0]]))
    assert to_meters(homography, pixel)[0] == pytest.approx((70, 50), abs=0.01)


def test_three_points_are_not_enough():
    assert find_homography(as_seen(0, 9, 13)) is None


def test_points_that_contradict_each_other_are_not_trusted():
    points = as_seen(0, 9, 13, 15, 16, 30, 31, 17)
    shuffled = [
        PitchPoint(point.index, other.x, other.y, 0.9)
        for point, other in zip(points, points[3:] + points[:3], strict=True)
    ]
    assert find_homography(shuffled) is None
