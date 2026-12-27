import numpy as np
from conftest import GRASS

from football_analyzer.teams import Team, shirt_color, split_into_teams, to_hex

BOX = (20, 10, 60, 90)


def player_picture(shirt: tuple[int, int, int]) -> np.ndarray:
    """A shirt on grass, narrower than the box, as with a real player."""
    frame = np.full((100, 80, 3), GRASS, dtype=np.uint8)
    frame[15:55, 35:55] = shirt
    return frame


def lab(blue: int, green: int, red: int) -> np.ndarray:
    color = shirt_color(player_picture((blue, green, red)), BOX)
    assert color is not None
    return color


def test_shirt_color_ignores_the_grass():
    assert to_hex(lab(255, 255, 255)) == "#ffffff"


def test_box_with_only_grass_has_no_shirt_color():
    assert shirt_color(player_picture(GRASS), BOX) is None


def test_box_outside_the_frame_has_no_shirt_color():
    assert shirt_color(player_picture((0, 0, 255)), (200, 200, 240, 280)) is None


def test_similar_shirts_end_up_in_the_same_team():
    colors = {
        7: lab(250, 250, 250),
        3: lab(110, 40, 30),
        9: lab(225, 230, 235),
        4: lab(130, 60, 45),
        5: lab(95, 30, 20),
    }
    assert split_into_teams(colors) == {
        3: Team.A,
        4: Team.A,
        5: Team.A,
        7: Team.B,
        9: Team.B,
    }


def test_one_player_is_not_enough_to_find_teams():
    assert split_into_teams({1: lab(250, 250, 250)}) == {}
