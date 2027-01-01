"""Find the space that opens behind a defender who leaves their place to go to an opponent.

For each defender we ask: which squares would their team still reach first if this defender
had stayed, but now an opponent reaches first? That is the space they opened by leaving.
"""

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from math import dist, hypot

import cv2
import numpy as np

from football_analyzer.marking import Position, Positions, goals_to_defend
from football_analyzer.space import COLUMNS, NEARBY, ROWS, distances_to_squares
from football_analyzer.teams import Team

# A defender left their place if, within this time, they moved this many meters more than
# their team did, and ended up near an opponent they were not near before.
LEAVING_SECONDS = 2.0
LEAVING_DISTANCE = 3.0
MIN_APPROACH = 2.0
NEAR_OPPONENT = 6.0
# Smaller openings than this, in square meters, are not worth showing.
MIN_AREA = 40
# An opening has to last this long, and is followed for at most this long after leaving.
MIN_SECONDS = 0.5
MAX_SECONDS = 5.0
# An opponent runs into the space if they are at most this far from it, in meters, and
# get this much closer to it in a second.
MAX_RUN_DISTANCE = 10.0
RUNNING_SPEED = 2.0
MIN_RUN_TOWARDS = 1.0


@dataclass(frozen=True)
class OpenedSpace:
    """Space that is open in one frame because `defender` left it to go to `target`.

    `place` is where the defender would be if they had stayed with their team. `squares`
    are 1 meter wide, as in space.py. `runner` is an opponent who is running into the
    space, or None.
    """

    defender: int
    target: int
    place: Position
    squares: np.ndarray
    runner: int | None

    @property
    def area(self) -> int:
        """In square meters."""
        return int(np.count_nonzero(self.squares))


def find_opened_space(
    positions: Positions,
    velocities: Positions,
    teams: Mapping[int, Team],
    goalkeepers: Collection[int],
    teams_with_ball: list[Team | None],
    visible: list[np.ndarray | None],
    fps: float,
) -> list[list[OpenedSpace]]:
    """Return the spaces that are open in each frame.

    `teams` holds the players to include, and `visible` the squares the camera shows.
    """
    result: list[list[OpenedSpace]] = [[] for _ in teams_with_ball]
    goals = goals_to_defend(positions, teams)
    if not goals:
        return result
    clip = _Clip(positions, velocities, teams, teams_with_ball, visible, goals)

    for defender in sorted(set(teams) - set(goalkeepers)):
        number = round(LEAVING_SECONDS * fps)
        reported = -1  # the last frame that already has a space of this defender
        while number < len(teams_with_ball):
            left_at = number - round(LEAVING_SECONDS * fps)
            target = clip.target(defender, left_at, number)
            found: list[tuple[int, OpenedSpace]] = []
            if target is not None:
                # They were already on their way before they got near the opponent.
                for earlier in range(number - 1, max(left_at, reported), -1):
                    space = clip.opened(defender, target, left_at, earlier)
                    if space is None:
                        break
                    found.insert(0, (earlier, space))
                # Keep measuring from the place they left, also after they stop moving.
                for later in range(number, min(number + round(MAX_SECONDS * fps), len(result))):
                    space = clip.opened(defender, target, left_at, later)
                    if space is None:
                        break
                    found.append((later, space))
            if len(found) >= MIN_SECONDS * fps:
                for later, space in found:
                    result[later].append(space)
                number = reported = found[-1][0]
            number += 1
    return result


@dataclass(frozen=True)
class _Clip:
    positions: Positions
    velocities: Positions
    teams: Mapping[int, Team]
    teams_with_ball: list[Team | None]
    visible: list[np.ndarray | None]
    goals: Mapping[Team, Position]

    def target(self, defender: int, left_at: int, number: int) -> int | None:
        """Return the opponent a defender left their place for, or None if they didn't."""
        place = self._place_if_stayed(defender, left_at, number)
        if place is None or not self._defends(defender, number):
            return None
        here = self.positions[number, defender]
        if dist(here, place) < LEAVING_DISTANCE:
            return None
        opponents = [
            (dist(here, self.positions[number, i]), i)
            for i, team in self.teams.items()
            if team is not self.teams[defender] and (number, i) in self.positions
        ]
        distance, target = min(opponents, default=(np.inf, -1))
        if distance > NEAR_OPPONENT:
            return None
        approach = dist(place, self.positions[number, target]) - distance
        return target if approach >= MIN_APPROACH else None

    def opened(self, defender: int, target: int, left_at: int, number: int) -> OpenedSpace | None:
        place = self._place_if_stayed(defender, left_at, number)
        visible = self.visible[number]
        if place is None or visible is None or not self._defends(defender, number):
            return None
        here = self.positions[number, defender]
        if dist(here, place) < LEAVING_DISTANCE:
            return None  # they are back

        ids = [i for i in self.teams if (number, i) in self.positions]
        distances = distances_to_squares(
            np.array([self.positions[number, i] for i in ids]),
            np.array([self.velocities.get((number, i), (0.0, 0.0)) for i in ids]),
        )
        own_team = np.array([self.teams[i] is self.teams[defender] for i in ids])
        if own_team.all():
            return None
        opponents, team = distances[~own_team].min(axis=0), distances[own_team].min(axis=0)
        if_stayed = distances_to_squares(np.array([place]), np.zeros((1, 2)))[0]
        behind = self._behind(here, self.goals[self.teams[defender]])
        squares = _largest_piece(
            visible & behind & (if_stayed <= NEARBY) & (if_stayed < opponents) & (opponents < team)
        )
        if np.count_nonzero(squares) < MIN_AREA:
            return None
        others = [i for i, own in zip(ids, own_team, strict=True) if not own and i != target]
        return OpenedSpace(defender, target, place, squares, self._runner(others, squares, number))

    def _defends(self, defender: int, number: int) -> bool:
        with_ball = self.teams_with_ball[number]
        return with_ball is not None and with_ball is not self.teams[defender]

    def _place_if_stayed(self, defender: int, left_at: int, number: int) -> Position | None:
        """Where a defender would be if they had only moved along with their team."""
        if (left_at, defender) not in self.positions or (number, defender) not in self.positions:
            return None
        moves = [
            np.subtract(self.positions[number, i], self.positions[left_at, i])
            for i, team in self.teams.items()
            if team is self.teams[defender]
            and i != defender
            and (number, i) in self.positions
            and (left_at, i) in self.positions
        ]
        if not moves:
            return None
        x, y = self.positions[left_at, defender] + np.mean(moves, axis=0)
        return float(x), float(y)

    @staticmethod
    def _behind(here: Position, goal: Position) -> np.ndarray:
        """Return the squares that are closer to the defended goal line than the defender."""
        x = np.arange(COLUMNS) + 0.5
        closer = np.abs(x - goal[0]) < abs(here[0] - goal[0])
        return np.broadcast_to(closer, (ROWS, COLUMNS))

    def _runner(self, others: list[int], squares: np.ndarray, number: int) -> int | None:
        """Return the opponent nearest to the space among those who run into it."""
        rows, columns = np.nonzero(squares)
        runners = []
        for i in others:
            (x, y), (vx, vy) = self.positions[number, i], self.velocities.get((number, i), (0, 0))
            if hypot(vx, vy) < RUNNING_SPEED:
                continue
            now = np.hypot(columns + 0.5 - x, rows + 0.5 - y)
            soon = np.hypot(columns + 0.5 - x - vx, rows + 0.5 - y - vy)
            # Compared with its middle, so that running on inside the space counts too.
            if now.min() <= MAX_RUN_DISTANCE and now.mean() - soon.mean() >= MIN_RUN_TOWARDS:
                runners.append((float(now.min()), i))
        return min(runners)[1] if runners else None


def _largest_piece(squares: np.ndarray) -> np.ndarray:
    """Keep only the largest group of squares that touch each other."""
    _, labels = cv2.connectedComponents(squares.astype(np.uint8), connectivity=4)
    sizes = Counter(labels[squares].tolist())
    if not sizes:
        return squares
    return labels == sizes.most_common(1)[0][0]
