import numpy as np

from football_analyzer.identity import find_old_ids, find_shirt_changes
from football_analyzer.teams import Team
from football_analyzer.tracking import Role

FPS = 25


def ids(tracks, teams=None, roles=None):
    """`tracks` is, by id: first frame, last frame, and the place on the pitch."""
    measured = {
        (number, track_id): np.array(place, dtype=float)
        for track_id, (first, last, place) in tracks.items()
        for number in range(first, last + 1)
    }
    roles = {track_id: Role.PLAYER for track_id in tracks} | (roles or {})
    teams = {track_id: Team.A for track_id in tracks} | (teams or {})
    return find_old_ids(measured, roles, teams, FPS)


def test_player_hidden_for_a_moment_gets_the_old_id_back():
    assert ids({1: (0, 50, (40, 17)), 9: (60, 90, (42, 17))}) == {9: 1}


def test_player_hidden_twice_gets_the_first_id():
    tracks = {1: (0, 50, (40, 17)), 5: (53, 60, (40, 17)), 9: (65, 90, (40, 17))}
    assert ids(tracks) == {5: 1, 9: 1}


def test_nearest_of_two_lost_players_is_chosen():
    tracks = {1: (0, 50, (40, 17)), 2: (0, 50, (43, 17)), 9: (60, 90, (42.5, 17))}
    assert ids(tracks) == {9: 2}


def test_one_lost_player_does_not_become_two():
    assert ids({1: (0, 50, (40, 17)), 8: (60, 90, (40, 17)), 9: (60, 90, (41, 17))}) == {8: 1}


def test_new_id_is_kept_when_it_can_not_be_the_same_person():
    lost = (0, 50, (40, 17))
    assert ids({1: lost, 9: (60, 90, (60, 17))}) == {}  # too far
    assert ids({1: lost, 9: (100, 120, (40, 17))}) == {}  # too long ago
    assert ids({1: lost, 9: (50, 90, (40, 17))}) == {}  # both seen in the same frame
    assert ids({1: lost, 9: (60, 90, (40, 17))}, teams={9: Team.B}) == {}
    assert ids({1: lost, 9: (60, 90, (40, 17))}, roles={9: Role.REFEREE}) == {}


WHITE, BLUE = np.array([250.0, 128, 128]), np.array([60.0, 140, 90])


def shirt_changes(*shirts):
    colors = {(number, 1): color for number, color in enumerate(shirts)}
    return find_shirt_changes(colors, {Team.A: WHITE, Team.B: BLUE}, FPS)


def test_id_that_moves_to_the_other_team_is_found():
    assert shirt_changes(*[WHITE] * 60, *[BLUE] * 60) == [(60, 1)]


def test_wrong_color_for_a_moment_is_not_a_change():
    assert shirt_changes(*[WHITE] * 60, *[BLUE] * 15, *[WHITE] * 60) == []


def test_nothing_changes_when_only_one_team_is_known():
    assert find_shirt_changes({(0, 1): WHITE}, {Team.A: WHITE}, FPS) == []
