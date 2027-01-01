import numpy as np

from football_analyzer.space import (
    COLUMNS,
    ROWS,
    controlled_squares,
    distances_to_squares,
    free_space,
    visible_squares,
)

EVERYTHING = np.full((ROWS, COLUMNS), True)
STANDING = (0.0, 0.0)


def distances(*players):
    """Each player is a place and a velocity."""
    positions, velocities = zip(*players, strict=True)
    return distances_to_squares(np.array(positions), np.array(velocities))


def test_square_belongs_to_the_nearest_team_and_the_middle_is_contested():
    left, right = distances(((40, 34), STANDING)), distances(((60, 34), STANDING))
    ours = controlled_squares(left, right, EVERYTHING)
    theirs = controlled_squares(right, left, EVERYTHING)
    assert ours[34, 45] and not theirs[34, 45]
    assert theirs[34, 55] and not ours[34, 55]
    assert not ours[34, 50] and not theirs[34, 50]


def test_runner_controls_what_is_ahead_of_them():
    # Halfway between the two, but only one of them is running there.
    runner, standing = distances(((40, 34), (6, 0))), distances(((60, 34), STANDING))
    assert controlled_squares(runner, standing, EVERYTHING)[34, 50]


def test_lone_player_has_a_full_circle_of_space():
    space = free_space(
        distances(((50, 34), STANDING))[0], distances(((100, 34), STANDING)), EVERYTHING
    )
    assert abs(space - np.pi * 10**2) < 5


def test_close_opponent_takes_half_of_the_space():
    own = distances(((50, 34), STANDING))[0]
    space = free_space(own, distances(((50.2, 34), STANDING)), EVERYTHING)
    assert 140 < space < 175


def test_only_visible_squares_count():
    # The frame shows x from 0 to 50 and y from 0 to 68, at ten pixels per meter.
    visible = visible_squares(np.diag([0.1, 0.1, 1.0]), (500, 680))
    assert visible[:, :50].all()
    assert not visible[:, 50:].any()
    own, far = distances(((50, 34), STANDING)), distances(((100, 34), STANDING))
    assert 150 < free_space(own[0], far, visible) < 165
