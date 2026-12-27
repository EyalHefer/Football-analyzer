"""Combine what was seen in single frames into one consistent description of the clip.

Some questions can't be answered from one frame: which of the ball-like things is the
ball, what someone's role is, and which team they play for. Here the whole clip is known.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from math import hypot
from typing import Any

import numpy as np

from football_analyzer.ball import BallCandidate, BallPosition, choose_ball_path
from football_analyzer.teams import Team, median_color, split_into_teams, to_hex
from football_analyzer.tracking import Role, TrackedPerson

# The model often calls a goalkeeper a player but almost never the other way around, so
# this share of "goalkeeper" frames is enough to decide.
MIN_GOALKEEPER_SHARE = 0.1


@dataclass(frozen=True)
class VideoInfo:
    name: str
    width: int
    height: int
    fps: float


@dataclass(frozen=True)
class FrameObservation:
    """What was seen in one frame, before looking at the rest of the clip."""

    people: list[TrackedPerson]
    shirt_colors: dict[int, np.ndarray]  # by track id; people with no clear shirt are absent
    ball_candidates: list[BallCandidate]


@dataclass(frozen=True)
class Person:
    """One person in one frame. `team` is None for referees and when it isn't known."""

    track_id: int
    role: Role
    team: Team | None
    box: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class FrameAnalysis:
    people: list[Person]
    ball: BallPosition | None


@dataclass(frozen=True)
class ClipAnalysis:
    video: VideoInfo
    shirt_color_by_team: dict[Team, str]
    frames: list[FrameAnalysis]

    def to_dict(self) -> dict[str, Any]:
        """Return plain data, ready to be saved as JSON."""
        return {
            "video": {
                "name": self.video.name,
                "width": self.video.width,
                "height": self.video.height,
                "fps": self.video.fps,
            },
            "teams": {
                team.value: {"shirt_color": color}
                for team, color in self.shirt_color_by_team.items()
            },
            "frames": [
                {
                    "frame": number,
                    "time": round(number / self.video.fps, 3),
                    "ball": _ball_to_dict(frame.ball),
                    "people": [_person_to_dict(person) for person in frame.people],
                }
                for number, frame in enumerate(self.frames)
            ],
        }


def analyze_clip(video: VideoInfo, observations: list[FrameObservation]) -> ClipAnalysis:
    roles = decide_roles(observations)

    colors: defaultdict[int, list[np.ndarray]] = defaultdict(list)
    for observation in observations:
        for track_id, color in observation.shirt_colors.items():
            colors[track_id].append(color)
    # Goalkeepers and referees wear other colors, so only outfield players are grouped.
    player_colors = {
        track_id: median_color(seen)
        for track_id, seen in colors.items()
        if roles[track_id] is Role.PLAYER
    }
    teams = split_into_teams(player_colors)
    shirt_color_by_team = {
        team: to_hex(median_color([player_colors[i] for i, t in teams.items() if t is team]))
        for team in Team
        if team in teams.values()
    }
    teams = teams | goalkeeper_teams(observations, roles, teams)

    ball = choose_ball_path(
        [observation.ball_candidates for observation in observations], video.fps, video.width
    )
    frames = [
        FrameAnalysis(
            people=[
                Person(
                    person.track_id,
                    roles[person.track_id],
                    teams.get(person.track_id),
                    person.box,
                    person.confidence,
                )
                for person in observation.people
            ],
            ball=position,
        )
        for observation, position in zip(observations, ball, strict=True)
    ]
    return ClipAnalysis(video, shirt_color_by_team, frames)


def decide_roles(observations: list[FrameObservation]) -> dict[int, Role]:
    """Give each track id one role for the whole clip: the one it was seen in most."""
    votes: defaultdict[int, Counter[Role]] = defaultdict(Counter)
    for observation in observations:
        for person in observation.people:
            votes[person.track_id][person.role] += 1

    roles = {}
    for track_id, count in votes.items():
        role = count.most_common(1)[0][0]
        is_goalkeeper = count[Role.GOALKEEPER] >= MIN_GOALKEEPER_SHARE * count.total()
        roles[track_id] = Role.GOALKEEPER if is_goalkeeper else role
    return roles


def goalkeeper_teams(
    observations: list[FrameObservation], roles: Mapping[int, Role], teams: Mapping[int, Team]
) -> dict[int, Team]:
    """Put each goalkeeper in the team whose players are, on average, closer to them.

    A goalkeeper's shirt matches neither team. Their own team usually stands closer,
    because it defends that goal. This is a rule of thumb: it can fail when one team
    is attacking with almost everyone.
    """
    distances: defaultdict[int, dict[Team, list[float]]] = defaultdict(
        lambda: {team: [] for team in Team}
    )
    for observation in observations:
        for keeper in observation.people:
            if roles[keeper.track_id] is not Role.GOALKEEPER:
                continue
            for player in observation.people:
                if player.track_id in teams:
                    distance = _distance_between_feet(keeper, player)
                    distances[keeper.track_id][teams[player.track_id]].append(distance)
    return {
        keeper: min(Team, key=lambda team: float(np.mean(by_team[team])))
        for keeper, by_team in distances.items()
        if all(by_team.values())
    }


def _distance_between_feet(one: TrackedPerson, other: TrackedPerson) -> float:
    (left, _, right, bottom), (other_left, _, other_right, other_bottom) = one.box, other.box
    return hypot((left + right - other_left - other_right) / 2, bottom - other_bottom)


def _ball_to_dict(ball: BallPosition | None) -> dict[str, Any] | None:
    if ball is None:
        return None
    return {
        "x": round(ball.x, 1),
        "y": round(ball.y, 1),
        "confidence": None if ball.confidence is None else round(ball.confidence, 3),
    }


def _person_to_dict(person: Person) -> dict[str, Any]:
    return {
        "id": person.track_id,
        "role": person.role.value,
        "team": None if person.team is None else person.team.value,
        "box": [round(value, 1) for value in person.box],
        "confidence": round(person.confidence, 3),
    }
