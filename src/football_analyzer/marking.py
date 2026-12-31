"""Find out who is marking whom.

Marking means staying close to an opponent, usually between them and the goal. The video
doesn't show what a defender was told to do, so this is what they did, not what they meant.
"""

from collections import Counter
from collections.abc import Mapping
from math import dist, hypot

import numpy as np

from football_analyzer.ball import BallPosition
from football_analyzer.pitch import LENGTH, WIDTH
from football_analyzer.steady import steadiest_choice
from football_analyzer.teams import Team
from football_analyzer.tracking import TrackedPerson

# A marker is expected to stand this far from the opponent, towards their own goal.
GOAL_SIDE = 1.0
# A defender further than this from every opponent's marking spot is marking nobody.
MAX_DISTANCE = 6.0
# What changing to another opponent costs, in meters times seconds. With 2, a change pays
# off if the new opponent is, for example, 1 meter closer for more than 2 seconds.
CHANGE_COST = 2.0
# Someone seen for less time than this in the whole clip is likely a false detection.
MIN_SEEN_SECONDS = 1.0
# The ball belongs to the nearest player, if it is at most this far from their box, in
# player heights. Half a height is a bit less than a meter.
BALL_REACH = 0.5
# A team takes the ball over once it was near it for this long. Less than that is often
# just the ball passing by.
TAKEOVER_SECONDS = 0.2

Position = tuple[float, float]
Positions = Mapping[tuple[int, int], Position]  # meters, by (frame number, track id)


def goals_to_defend(positions: Positions, teams: Mapping[int, Team]) -> dict[Team, Position]:
    """Return the middle of the goal that each team defends.

    The defending side stands closer to its own goal than the attackers do, so the team
    that is on average further left defends the left goal. Returns nothing if only one
    team was seen.
    """
    places: dict[Team, list[float]] = {team: [] for team in Team}
    for (_, track_id), (x, _) in positions.items():
        if track_id in teams:
            places[teams[track_id]].append(x)
    if not all(places.values()):
        return {}
    left, right = sorted(Team, key=lambda team: float(np.mean(places[team])))
    return {left: (0.0, WIDTH / 2), right: (LENGTH, WIDTH / 2)}


def find_teams_with_ball(
    ball: list[BallPosition | None],
    people: list[list[TrackedPerson]],
    teams: Mapping[int, Team],
    fps: float,
) -> list[Team | None]:
    """Return which team has the ball in each frame.

    The distance is measured in the picture and not on the map, because the map is wrong
    while the ball is in the air, for example when someone heads it. While nobody is near
    the ball, as in a long pass, it stays with the team that had it last. None means that
    nobody has had it yet.
    """
    nearest: list[Team | None] = []
    for place, in_frame in zip(ball, people, strict=True):
        distances = [
            (_heights_from_box(place, person.box), person.track_id)
            for person in in_frame
            if place is not None and person.track_id in teams
        ]
        distance, track_id = min(distances, default=(np.inf, None))
        nearest.append(teams[track_id] if track_id is not None and distance <= BALL_REACH else None)

    touches = [number for number, team in enumerate(nearest) if team is not None]
    if not touches:
        return [None] * len(ball)
    # Each frame in which the other team is near the ball counts against a team.
    costs = np.array([[near not in (None, team) for team in Team] for near in nearest], dtype=float)
    # Going from the end to the start puts each change at the new team's first touch, and
    # not right after the old team's last one.
    choices = steadiest_choice(costs[::-1], TAKEOVER_SECONDS * fps)[::-1]
    return [
        list(Team)[choice] if number >= touches[0] else None
        for number, choice in enumerate(choices)
    ]


def _heights_from_box(ball: BallPosition, box: tuple[float, float, float, float]) -> float:
    """How far the ball is from someone's box, compared with how tall they look."""
    left, top, right, bottom = box
    across = max(left - ball.x, 0, ball.x - right)
    down = max(top - ball.y, 0, ball.y - bottom)
    return hypot(across, down) / (bottom - top)


def find_marking(
    positions: Positions, teams: Mapping[int, Team], teams_with_ball: list[Team | None], fps: float
) -> dict[tuple[int, int], int]:
    """Return the opponent each defender marks, by (frame number, defender's id).

    `teams` should hold only outfield players. A defender who marks nobody is left out,
    and so is everyone in the team that has the ball.
    """
    seen = Counter(track_id for _, track_id in positions)
    players = {i: team for i, team in teams.items() if seen[i] >= MIN_SEEN_SECONDS * fps}
    goals = goals_to_defend(positions, players)
    if not goals:
        return {}

    marking = {}
    for defender, team in players.items():
        opponents = [i for i, other in players.items() if other is not team]
        frames = [n for n in range(len(teams_with_ball)) if (n, defender) in positions]
        distances = np.array(
            [
                [
                    _distance_to_spot(positions, number, defender, opponent, goals[team])
                    for opponent in opponents
                ]
                # The last choice is to mark nobody.
                + [MAX_DISTANCE]
                for number in frames
            ]
        )
        # The whole clip is used, also when the defender's team has the ball, so that a
        # short loss of the ball doesn't start everything over.
        choices = steadiest_choice(distances, CHANGE_COST * fps)
        for number, choice in zip(frames, choices, strict=True):
            with_ball = teams_with_ball[number]
            if choice == len(opponents) or with_ball is None or with_ball is team:
                continue
            if (number, opponents[choice]) in positions:
                marking[number, defender] = opponents[choice]
    return marking


def _distance_to_spot(
    positions: Positions, number: int, defender: int, opponent: int, goal: Position
) -> float:
    """How far a defender is from the best place to mark an opponent: just goal-side of them."""
    if (number, opponent) not in positions:
        # Hidden for a moment, or out of the picture. This is neither for nor against them.
        return MAX_DISTANCE
    x, y = positions[number, opponent]
    to_goal = dist((x, y), goal)
    share = min(GOAL_SIDE / to_goal, 1.0) if to_goal > 0 else 0.0
    spot = (x + share * (goal[0] - x), y + share * (goal[1] - y))
    return dist(positions[number, defender], spot)
