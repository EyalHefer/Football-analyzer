from football_analyzer.ball import BallPosition
from football_analyzer.marking import find_marking, find_teams_with_ball, goals_to_defend
from football_analyzer.teams import Team
from football_analyzer.tracking import Role, TrackedPerson

FPS = 25
DEFENDER, ATTACKER, OTHER = 1, 2, 3
# Team B defends the left goal.
TEAMS = {DEFENDER: Team.B, ATTACKER: Team.A, OTHER: Team.A}


def mark(frames, with_ball=Team.A):
    """`frames` holds the places by id, one dictionary per frame."""
    positions = {(n, i): place for n, places in enumerate(frames) for i, place in places.items()}
    marking = find_marking(positions, TEAMS, [with_ball] * len(frames), FPS)
    return [marking.get((number, DEFENDER)) for number in range(len(frames))]


def test_each_team_defends_the_goal_it_stands_closer_to():
    goals = goals_to_defend({(0, DEFENDER): (20, 30), (0, ATTACKER): (25, 30)}, TEAMS)
    assert goals == {Team.B: (0, 34), Team.A: (105, 34)}


def test_goals_are_unknown_when_only_one_team_is_seen():
    assert goals_to_defend({(0, ATTACKER): (25, 30)}, TEAMS) == {}


def test_defender_marks_the_opponent_they_stay_close_to():
    frame = {DEFENDER: (20, 34), ATTACKER: (22, 34), OTHER: (26, 34)}
    assert mark([frame] * 50) == [ATTACKER] * 50


def test_opponent_with_the_defender_on_their_goal_side_is_chosen_at_the_same_distance():
    # Both are 2 meters away, but the defender stands between only one of them and the goal.
    frame = {DEFENDER: (20, 34), OTHER: (20, 36), ATTACKER: (22, 34)}
    assert mark([frame] * 50) == [ATTACKER] * 50


def test_defender_far_from_everyone_marks_nobody():
    frame = {DEFENDER: (20, 34), ATTACKER: (30, 34), OTHER: (30, 50)}
    assert mark([frame] * 50) == [None] * 50


def test_team_with_the_ball_marks_nobody():
    frame = {DEFENDER: (20, 34), ATTACKER: (22, 34), OTHER: (26, 34)}
    assert mark([frame] * 50, with_ball=Team.B) == [None] * 50
    assert mark([frame] * 50, with_ball=None) == [None] * 50


def test_opponent_who_only_runs_past_is_not_marked():
    frames = [
        {DEFENDER: (20, 34), ATTACKER: (23, 34), OTHER: (21, 34 + (n - 40) * 0.3)}
        for n in range(80)
    ]
    assert mark(frames) == [ATTACKER] * 80


def test_change_of_marker_is_found_when_it_happens():
    near, far = (22, 34), (32, 34)
    frames = [{DEFENDER: (20, 34), ATTACKER: near, OTHER: far}] * 40
    frames += [{DEFENDER: (20, 34), ATTACKER: far, OTHER: near}] * 40
    assert mark(frames) == [ATTACKER] * 40 + [OTHER] * 40


def test_marking_survives_an_opponent_who_is_hidden_for_a_moment():
    frame = {DEFENDER: (20, 34), ATTACKER: (22, 34), OTHER: (24.5, 34)}
    hidden = {DEFENDER: (20, 34), OTHER: (24.5, 34)}
    assert mark([frame] * 40 + [hidden] * 5 + [frame] * 40) == (
        [ATTACKER] * 40 + [None] * 5 + [ATTACKER] * 40
    )


def test_false_detection_is_not_marked():
    frame = {DEFENDER: (20, 34), ATTACKER: (24, 34)}
    assert mark([frame] * 40 + [frame | {OTHER: (21, 34)}] * 5 + [frame] * 40) == [ATTACKER] * 85


def with_ball(places):
    people = [
        TrackedPerson(DEFENDER, Role.PLAYER, (200, 100, 220, 160), 0.9),
        TrackedPerson(ATTACKER, Role.PLAYER, (400, 100, 420, 160), 0.9),
    ]
    ball = [None if place is None else BallPosition(*place, 0.9) for place in places]
    return find_teams_with_ball(ball, [people] * len(ball), TEAMS, FPS)


AT_DEFENDER, AT_ATTACKER, IN_BETWEEN = (225, 155), (425, 155), (300, 155)


def test_ball_belongs_to_the_team_of_the_nearest_player():
    assert with_ball([AT_ATTACKER] * 30) == [Team.A] * 30


def test_team_keeps_the_ball_during_a_long_pass():
    assert with_ball([AT_ATTACKER] * 30 + [IN_BETWEEN] * 60 + [None] * 60) == [Team.A] * 150


def test_ball_that_passes_near_an_opponent_does_not_change_teams():
    places = [AT_ATTACKER] * 30 + [AT_DEFENDER] * 3 + [AT_ATTACKER] * 30
    assert with_ball(places) == [Team.A] * 63


def test_nobody_has_the_ball_before_it_is_seen_near_someone():
    assert with_ball([None] * 60) == [None] * 60


def test_header_counts_as_having_the_ball():
    assert with_ball([(410, 90)] * 30) == [Team.A] * 30


def test_other_team_gets_the_ball_at_its_first_touch():
    places = [AT_ATTACKER] * 30 + [IN_BETWEEN] * 20 + [AT_DEFENDER] * 30
    assert with_ball(places) == [Team.A] * 50 + [Team.B] * 30
