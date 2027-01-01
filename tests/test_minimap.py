import numpy as np

from football_analyzer.analysis import FrameAnalysis, Person
from football_analyzer.minimap import BORDER, GRASS, UNSEEN_GRASS, add_minimap, draw_minimap
from football_analyzer.rendering import COLOR_BY_TEAM
from football_analyzer.teams import Team
from football_analyzer.tracking import Role

# The frame is 525 by 680 pixels and shows the left half of the pitch from above.
FRAME_SIZE = (525, 680)
TO_PITCH = np.diag([0.1, 0.1, 1.0])
PIXELS_PER_METER = 4
MAP_WIDTH = round((105 + 2 * BORDER) * PIXELS_PER_METER)


def color_at(minimap: np.ndarray, x: float, y: float) -> tuple[int, ...]:
    row, column = (round((value + BORDER) * PIXELS_PER_METER) for value in (y, x))
    return tuple(minimap[row, column])


def player_at(x: float, y: float) -> Person:
    return Person(1, Role.PLAYER, Team.A, (0, 0, 10, 10), 0.9, position=(x, y))


def draw(*people: Person) -> np.ndarray:
    minimap = draw_minimap(FrameAnalysis(list(people), None, None, TO_PITCH), FRAME_SIZE, MAP_WIDTH)
    assert minimap is not None
    return minimap


def test_player_is_drawn_at_their_position():
    minimap = draw(player_at(30, 20))
    assert color_at(minimap, 30, 20) == COLOR_BY_TEAM[Team.A]
    assert color_at(minimap, 35, 20) == GRASS


def test_part_the_camera_does_not_show_is_darker():
    minimap = draw()
    assert color_at(minimap, 30, 20) == GRASS
    assert color_at(minimap, 75, 20) == UNSEEN_GRASS


def test_person_far_outside_the_pitch_is_left_out():
    assert np.array_equal(draw(player_at(30, 90)), draw())


def test_frame_is_unchanged_when_the_pitch_is_not_recognized():
    frame = np.zeros((680, 525, 3), dtype=np.uint8)
    add_minimap(frame, FrameAnalysis([], None))
    assert not frame.any()


def test_line_joins_a_defender_and_the_opponent_they_mark():
    opponent = Person(2, Role.PLAYER, Team.A, (0, 0, 10, 10), 0.9, position=(40, 20))
    defender = Person(1, Role.PLAYER, Team.B, (0, 0, 10, 10), 0.9, position=(30, 20), marking=2)
    assert color_at(draw(defender, opponent), 35, 20) == COLOR_BY_TEAM[Team.B]


def test_grass_gets_the_color_of_the_team_that_controls_it():
    squares = np.zeros((68, 105), dtype=bool)
    squares[20, 30] = True
    frame = FrameAnalysis([], None, None, TO_PITCH, control={Team.A: squares})
    minimap = draw_minimap(frame, FRAME_SIZE, MAP_WIDTH)
    assert minimap is not None
    blue, green, red = color_at(minimap, 30.5, 20.5)
    assert red > GRASS[2] and green < GRASS[1]
    assert color_at(minimap, 32.5, 20.5) == GRASS
