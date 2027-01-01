import numpy as np

from football_analyzer.analysis import FrameAnalysis, Person
from football_analyzer.ball import BallPosition
from football_analyzer.opened import OpenedSpace
from football_analyzer.rendering import (
    COLOR_BY_TEAM,
    OPENED_COLOR,
    REFEREE_COLOR,
    draw_frame,
    person_color,
)
from football_analyzer.teams import Team
from football_analyzer.tracking import Role

BOX = (50, 30, 80, 90)


def blank_frame() -> np.ndarray:
    return np.zeros((96, 160, 3), dtype=np.uint8)


def test_box_is_drawn_in_the_team_color_without_changing_the_input():
    frame = blank_frame()
    player = Person(7, Role.PLAYER, Team.B, BOX, 0.9)

    drawn = draw_frame(frame, FrameAnalysis([player], ball=None))

    assert tuple(drawn[60, 50]) == COLOR_BY_TEAM[Team.B]
    assert tuple(drawn[60, 65]) == (0, 0, 0)  # the inside of the box stays clear
    assert drawn[:27].any()  # the id is written above the box
    assert not frame.any()


def test_referee_has_their_own_color():
    assert person_color(Person(7, Role.REFEREE, None, BOX, 0.9)) == REFEREE_COLOR


def test_filled_in_ball_is_drawn_thinner_than_a_detected_one():
    def white_pixels(confidence: float | None) -> int:
        ball = BallPosition(80, 48, confidence)
        return int(np.count_nonzero(draw_frame(blank_frame(), FrameAnalysis([], ball))))

    assert 0 < white_pixels(None) < white_pixels(0.8)


def test_only_a_runner_gets_an_arrow():
    def is_drawn_right_of_the_box(speed: float) -> bool:
        player = Person(7, Role.PLAYER, Team.B, BOX, 0.9, position=(6.5, 9), velocity=(speed, 0))
        analysis = FrameAnalysis([player], None, to_pitch=np.diag([0.1, 0.1, 1.0]))
        return bool(draw_frame(blank_frame(), analysis)[:, 90:].any())

    assert is_drawn_right_of_the_box(5)
    assert not is_drawn_right_of_the_box(1)


def test_line_joins_a_defender_and_the_opponent_they_mark():
    opponent = Person(8, Role.PLAYER, Team.A, (120, 30, 140, 90), 0.9)

    def between_them(marking: int | None) -> tuple[int, ...]:
        defender = Person(7, Role.PLAYER, Team.B, BOX, 0.9, marking=marking)
        return tuple(draw_frame(blank_frame(), FrameAnalysis([defender, opponent], None))[90, 100])

    assert between_them(8) == COLOR_BY_TEAM[Team.B]
    assert between_them(None) == (0, 0, 0)
    assert between_them(99) == (0, 0, 0)  # the opponent isn't in this frame


def test_opened_space_is_painted_and_its_runner_gets_a_second_box():
    squares = np.zeros((68, 105), dtype=bool)
    squares[2:8, 10:15] = True  # x from 100 to 150 and y from 20 to 80, in pixels
    runner = Person(7, Role.PLAYER, Team.A, BOX, 0.9)

    def drawn(opened: list[OpenedSpace]) -> np.ndarray:
        frame = FrameAnalysis([runner], None, to_pitch=np.diag([0.1, 0.1, 1.0]), opened=opened)
        return draw_frame(blank_frame(), frame)

    painted = drawn([OpenedSpace(1, 2, (12.0, 5.0), squares, runner=7)])
    assert painted[50, 125].any() and not drawn([])[50, 125].any()
    assert tuple(painted[60, BOX[0] - 5]) == OPENED_COLOR
