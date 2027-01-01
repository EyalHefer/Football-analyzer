import numpy as np

from football_analyzer.opened import find_opened_space
from football_analyzer.space import COLUMNS, ROWS
from football_analyzer.teams import Team

FPS = 25
LEAVER, DEFENDER, TARGET, RUNNER, KEEPER = 1, 2, 3, 4, 5
# Team B defends the left goal.
TEAMS = {LEAVER: Team.B, DEFENDER: Team.B, KEEPER: Team.B, TARGET: Team.A, RUNNER: Team.A}
ALL_VISIBLE = np.full((ROWS, COLUMNS), True)


def story(
    leave=10.0, runner_y=50, run=0.0, drift=0.0, with_ball=Team.A, visible=ALL_VISIBLE, hidden=()
):
    """One defender walks `leave` meters up the pitch to an opponent, in 2 seconds.

    Another opponent starts next to the place they left, and runs `run` meters per second
    towards it. `drift` is how fast both teams move up the pitch together. The defender
    isn't seen in the `hidden` frames.
    """
    count = 4 * FPS
    positions, velocities = {}, {}
    for number in range(count):
        time = number / FPS
        places = {
            LEAVER: (30 + leave * min(time / 2, 1), 34),
            DEFENDER: (30, 4),
            KEEPER: (3, 34),
            TARGET: (43, 34),
            RUNNER: (30, runner_y - run * time),
        }
        for i, (x, y) in places.items():
            positions[number, i] = (x + drift * time, y)
        velocities[number, RUNNER] = (drift, -run)
        if number in hidden:
            del positions[number, LEAVER]
    return find_opened_space(
        positions, velocities, TEAMS, {KEEPER}, [with_ball] * count, [visible] * count, FPS
    )


def test_space_opens_behind_a_defender_who_leaves():
    (space,) = story()[-1]
    assert (space.defender, space.target) == (LEAVER, TARGET)
    rows, columns = np.nonzero(space.squares)
    assert space.area == len(rows) >= 40
    assert columns.max() < 40  # all of it is behind where the defender is now
    assert space.place == (30, 34)


def test_opponent_who_runs_into_the_space_is_named():
    assert story(run=3)[-1][0].runner == RUNNER


def test_opponent_who_stands_or_runs_away_is_not_named():
    assert story(run=0)[-1][0].runner is None
    runners = [space.runner for spaces in story(runner_y=42, run=-2.2) for space in spaces]
    assert runners and set(runners) == {None}


def test_nothing_opens_when_the_defender_stays():
    assert not any(story(leave=0))


def test_moving_together_with_the_team_is_not_leaving():
    assert not any(story(leave=0, drift=3))


def test_team_with_the_ball_opens_nothing():
    assert not any(story(with_ball=Team.B))


def test_space_that_is_not_visible_is_not_reported():
    assert not any(story(visible=~ALL_VISIBLE))


def test_space_is_reported_once_even_if_the_defender_is_hidden():
    frames = story(hidden=range(55, 58))
    assert not frames[56]
    assert len(frames[54]) == len(frames[60]) == 1
    assert max(len(spaces) for spaces in frames) == 1
