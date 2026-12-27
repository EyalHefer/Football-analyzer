import numpy as np

from football_analyzer.rendering import COLOR_BY_ROLE, draw_objects
from football_analyzer.tracking import Role, TrackedObject


def blank_frame() -> np.ndarray:
    return np.zeros((96, 160, 3), dtype=np.uint8)


def test_box_is_drawn_in_the_role_color_without_changing_the_input():
    frame = blank_frame()
    referee = TrackedObject(Role.REFEREE, (50, 30, 80, 90), 0.9, track_id=None)

    drawn = draw_objects(frame, [referee])

    assert tuple(drawn[60, 50]) == COLOR_BY_ROLE[Role.REFEREE]
    assert tuple(drawn[60, 65]) == (0, 0, 0)  # the inside of the box stays clear
    assert not frame.any()


def test_track_id_is_written_for_players_but_not_for_the_ball():
    def pixels_above_box(role: Role) -> int:
        obj = TrackedObject(role, (50, 40, 80, 90), 0.9, track_id=7)
        return int(np.count_nonzero(draw_objects(blank_frame(), [obj])[:37]))

    assert pixels_above_box(Role.PLAYER) > 0
    assert pixels_above_box(Role.BALL) == 0
