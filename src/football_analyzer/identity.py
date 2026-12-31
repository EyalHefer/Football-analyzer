"""Repair the ids of people that the tracker mixed up while they hid each other.

Two things go wrong when players pass in front of each other. The tracker may see someone
as a new person, or it may swap the ids of two people. Both would spoil everything we
follow over time, such as whom a player marks.
"""

from collections.abc import Mapping
from math import dist

import numpy as np

from football_analyzer.steady import steadiest_choice
from football_analyzer.teams import Team
from football_analyzer.tracking import Role

# Someone who was gone for longer than this could be anywhere, so they keep the new id.
MAX_GAP_SECONDS = 1.0
# How far a person may get while hidden, in meters per second.
MAX_SPEED = 8.0
# How far off a position may be, in meters, however short the gap was.
POSITION_ERROR = 1.5
# A shirt has to look like the other team's for about this long before we believe that the
# id moved to another player. Overlapping players mix colors for a moment.
SHIRT_CHANGE_SECONDS = 1.0


def find_shirt_changes(
    colors: Mapping[tuple[int, int], np.ndarray],
    team_colors: Mapping[Team, np.ndarray],
    fps: float,
) -> list[tuple[int, int]]:
    """Find where an id moved to a player of the other team.

    `colors` holds the shirt colors of players by (frame number, id), and so does the
    result: the first frame in which the id is on another player.
    A swap between two players of the same team can't be seen this way.
    """
    if len(team_colors) < 2:
        return []
    frames: dict[int, list[int]] = {}
    for number, track_id in sorted(colors):
        frames.setdefault(track_id, []).append(number)

    changes = []
    for track_id, numbers in frames.items():
        # 0 for the team whose color is nearer in that frame, and 1 for the other one.
        distances = np.array(
            [
                [np.linalg.norm(colors[number, track_id] - color) for color in team_colors.values()]
                for number in numbers
            ]
        )
        costs = (distances > distances.min(axis=1, keepdims=True)).astype(float)
        looks_like = steadiest_choice(costs, SHIRT_CHANGE_SECONDS * fps)
        changes += [
            (numbers[index], track_id)
            for index in range(1, len(numbers))
            if looks_like[index] != looks_like[index - 1]
        ]
    return sorted(changes)


def find_old_ids(
    measured: Mapping[tuple[int, int], np.ndarray],
    roles: Mapping[int, Role],
    teams: Mapping[int, Team],
    fps: float,
) -> dict[int, int]:
    """Return the old id of every id that continues an earlier one.

    `measured` holds positions in meters by (frame number, id). A new id continues an old
    one if it has the same role and team, and appears shortly after the old one was last
    seen, at a place that person could have reached. If several fit, the nearest is taken.
    """
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for number, track_id in sorted(measured):
        first.setdefault(track_id, number)
        last[track_id] = number

    old_ids: dict[int, int] = {}
    # The id and frame in which each person was last seen, by the id they started with.
    last_seen: dict[int, tuple[int, int]] = {}
    for new in sorted(first, key=lambda track_id: (first[track_id], track_id)):
        options = []
        for old, (track_id, end) in last_seen.items():
            seconds = (first[new] - end) / fps
            if not 0 < seconds <= MAX_GAP_SECONDS:
                continue
            if roles[old] is not roles[new] or teams.get(old) is not teams.get(new):
                continue
            distance = dist(measured[end, track_id], measured[first[new], new])
            if distance <= POSITION_ERROR + MAX_SPEED * seconds:
                options.append((distance, old))
        original = new
        if options:
            original = min(options)[1]
            old_ids[new] = original
        last_seen[original] = (new, last[new])
    return old_ids
