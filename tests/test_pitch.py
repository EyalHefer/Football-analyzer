import pytest

from football_analyzer.pitch import LENGTH, PITCH_POINTS, WIDTH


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
    assert PITCH_POINTS[index] == pytest.approx(expected)
