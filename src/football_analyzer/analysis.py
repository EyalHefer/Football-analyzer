"""Combine what was seen in single frames into one consistent description of the clip.

Some questions can't be answered from one frame: which of the ball-like things is the
ball, what someone's role is, and which team they play for. Here the whole clip is known.
"""

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from math import hypot
from typing import Any

import numpy as np

from football_analyzer.ball import BallCandidate, BallPosition, choose_ball_path
from football_analyzer.identity import find_old_ids, find_shirt_changes
from football_analyzer.marking import MIN_SEEN_SECONDS, find_marking, find_teams_with_ball
from football_analyzer.opened import OpenedSpace, find_opened_space
from football_analyzer.pitch import PitchPoint, convert, find_homography
from football_analyzer.space import (
    controlled_squares,
    distances_to_squares,
    free_space,
    visible_squares,
)
from football_analyzer.teams import Team, median_color, split_into_teams, to_hex
from football_analyzer.tracking import Role, TrackedPerson

# The model often calls a goalkeeper a player but almost never the other way around, so
# this share of "goalkeeper" frames is enough to decide.
MIN_GOALKEEPER_SHARE = 0.1
# Positions on the pitch are averaged over this long before and after each frame, because
# the boxes and the pitch points shake a little.
SMOOTHING_SECONDS = 0.2

# Speed is measured over this long before and after each frame. In the sample clip, half of
# this gave runs of 15 meters per second, which is faster than any human.
VELOCITY_SECONDS = 0.4

Position = tuple[float, float]  # (x, y) on the pitch in meters, see pitch.py
Track = dict[tuple[int, int], np.ndarray]  # (x, y) by (frame number, track id)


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
    pitch_points: list[PitchPoint] = field(default_factory=list)


@dataclass(frozen=True)
class Person:
    """One person in one frame. `team` is None for referees and when it isn't known.

    `position` is where their feet are on the pitch, in meters, or None if not known.
    `velocity` is how many meters they move along `x` and `y` in a second.
    `marking` is the id of the opponent they mark, or None if they mark nobody.
    `space` is how many square meters near them they would reach before any opponent.
    """

    track_id: int
    role: Role
    team: Team | None
    box: tuple[float, float, float, float]
    confidence: float
    position: Position | None = None
    velocity: tuple[float, float] | None = None
    marking: int | None = None
    space: int | None = None

    @property
    def speed(self) -> float | None:
        """In meters per second, whatever the direction."""
        return None if self.velocity is None else hypot(*self.velocity)


@dataclass(frozen=True)
class FrameAnalysis:
    """`to_pitch` converts pixels to meters, and is None if the pitch wasn't recognized.

    `ball_position` is in meters. It is wrong while the ball is in the air.
    `control` holds the squares that each team controls, see space.py. It is empty when
    only one team is seen. `opened` holds the spaces that defenders left open, see opened.py.
    """

    people: list[Person]
    ball: BallPosition | None
    ball_position: Position | None = None
    to_pitch: np.ndarray | None = None
    team_with_ball: Team | None = None
    control: dict[Team, np.ndarray] = field(default_factory=dict)
    opened: list[OpenedSpace] = field(default_factory=list)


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
                    "ball": _ball_to_dict(frame.ball, frame.ball_position),
                    "team_with_ball": frame.team_with_ball and frame.team_with_ball.value,
                    "opened_spaces": [_opened_to_dict(space) for space in frame.opened],
                    "people": [_person_to_dict(person) for person in frame.people],
                }
                for number, frame in enumerate(self.frames)
            ],
        }


def analyze_clip(video: VideoInfo, observations: list[FrameObservation]) -> ClipAnalysis:
    roles = decide_roles(observations)
    _, team_colors = outfield_teams(observations, roles)
    observations = undo_swaps(observations, roles, team_colors, video.fps)

    # Everything is decided again, now that each id is one person.
    roles = decide_roles(observations)
    teams, team_colors = outfield_teams(observations, roles)
    teams = teams | goalkeeper_teams(observations, roles, teams)

    ball = choose_ball_path(
        [observation.ball_candidates for observation in observations], video.fps, video.width
    )
    homographies = [find_homography(observation.pitch_points) for observation in observations]
    measured = measure_positions(observations, homographies)
    old_ids = find_old_ids(measured, roles, teams, video.fps)
    observations = [_rename(observation, old_ids) for observation in observations]
    measured = {(number, old_ids.get(i, i)): place for (number, i), place in measured.items()}

    positions = smooth_positions(measured, video.fps)
    velocities = measure_velocities(measured, video.fps)
    ball_positions = [
        _ball_on_pitch(ball_in_frame, homography)
        for ball_in_frame, homography in zip(ball, homographies, strict=True)
    ]
    places = {key: (float(place[0]), float(place[1])) for key, place in positions.items()}
    teams_with_ball = find_teams_with_ball(
        ball, [observation.people for observation in observations], teams, video.fps
    )
    outfield = {i: team for i, team in teams.items() if roles[i] is Role.PLAYER}
    marking = find_marking(places, outfield, teams_with_ball, video.fps)
    seen = Counter(person.track_id for observation in observations for person in observation.people)
    real_ids = {i for i in teams if seen[i] >= MIN_SEEN_SECONDS * video.fps}
    frames = [
        FrameAnalysis(
            people=[
                Person(
                    person.track_id,
                    roles[person.track_id],
                    teams.get(person.track_id),
                    person.box,
                    person.confidence,
                    places.get((number, person.track_id)),
                    _to_pair(velocities.get((number, person.track_id))),
                    marking.get((number, person.track_id)),
                )
                for person in observation.people
            ],
            ball=ball_in_frame,
            ball_position=ball_positions[number],
            to_pitch=homography,
            team_with_ball=teams_with_ball[number],
        )
        for number, (observation, ball_in_frame, homography) in enumerate(
            zip(observations, ball, homographies, strict=True)
        )
    ]
    frame_size = (video.width, video.height)
    frames = [add_space(frame, frame_size, real_ids) for frame in frames]
    opened = find_opened_space(
        places,
        {key: (float(speed[0]), float(speed[1])) for key, speed in velocities.items()},
        {i: teams[i] for i in real_ids},
        {i for i in real_ids if roles[i] is Role.GOALKEEPER},
        teams_with_ball,
        [None if h is None else visible_squares(h, frame_size) for h in homographies],
        video.fps,
    )
    frames = [replace(frame, opened=found) for frame, found in zip(frames, opened, strict=True)]
    return ClipAnalysis(video, {team: to_hex(color) for team, color in team_colors.items()}, frames)


def add_space(
    frame: FrameAnalysis, frame_size: tuple[int, int], real_ids: Collection[int]
) -> FrameAnalysis:
    """Add which squares each team controls, and how much space each player has.

    `real_ids` are the players to include, without the ones that are likely a mistake.
    """
    players = [
        person
        for person in frame.people
        if person.track_id in real_ids and person.position is not None
    ]
    if frame.to_pitch is None or len({person.team for person in players}) < 2:
        return frame

    visible = visible_squares(frame.to_pitch, frame_size)
    distances = distances_to_squares(
        np.array([person.position for person in players]),
        np.array([person.velocity or (0.0, 0.0) for person in players]),
    )
    in_team = {team: np.array([person.team is team for person in players]) for team in Team}
    space = {
        person.track_id: free_space(own, distances[~in_team[person.team]], visible)
        for person, own in zip(players, distances, strict=True)
        if person.team is not None
    }
    return replace(
        frame,
        people=[replace(person, space=space.get(person.track_id)) for person in frame.people],
        control={
            team: controlled_squares(distances[members], distances[~members], visible)
            for team, members in in_team.items()
        },
    )


def outfield_teams(
    observations: list[FrameObservation], roles: Mapping[int, Role]
) -> tuple[dict[int, Team], dict[Team, np.ndarray]]:
    """Return the team of each player, and the typical shirt color of each team.

    Goalkeepers and referees wear other colors, so they are left out.
    """
    colors: defaultdict[int, list[np.ndarray]] = defaultdict(list)
    for observation in observations:
        for track_id, color in observation.shirt_colors.items():
            if roles[track_id] is Role.PLAYER:
                colors[track_id].append(color)
    player_colors = {track_id: median_color(seen) for track_id, seen in colors.items()}
    teams = split_into_teams(player_colors)
    team_colors = {
        team: median_color([player_colors[i] for i, t in teams.items() if t is team])
        for team in Team
        if team in teams.values()
    }
    return teams, team_colors


def undo_swaps(
    observations: list[FrameObservation],
    roles: Mapping[int, Role],
    team_colors: Mapping[Team, np.ndarray],
    fps: float,
) -> list[FrameObservation]:
    """Give an id that moved to a player of the other team a new id from that frame on.

    `find_old_ids` can then connect each piece to the player it belongs to.
    """
    colors = {
        (number, track_id): color
        for number, observation in enumerate(observations)
        for track_id, color in observation.shirt_colors.items()
        if roles[track_id] is Role.PLAYER
    }
    changes = find_shirt_changes(colors, team_colors, fps)
    next_id = max(roles, default=0) + 1
    new_ids: dict[int, int] = {}
    result = []
    for number, observation in enumerate(observations):
        for change_frame, track_id in changes:
            if change_frame == number:
                new_ids[track_id] = next_id
                next_id += 1
        result.append(_rename(observation, new_ids))
    return result


def _rename(observation: FrameObservation, new_ids: Mapping[int, int]) -> FrameObservation:
    """Replace the ids that appear in `new_ids`, and keep the others."""
    return replace(
        observation,
        people=[
            replace(person, track_id=new_ids.get(person.track_id, person.track_id))
            for person in observation.people
        ],
        shirt_colors={
            new_ids.get(track_id, track_id): color
            for track_id, color in observation.shirt_colors.items()
        },
    )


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


def measure_positions(
    observations: list[FrameObservation], homographies: list[np.ndarray | None]
) -> Track:
    """Return where each person's feet are, in meters, in each frame on its own."""
    measured = {}
    for number, (observation, homography) in enumerate(
        zip(observations, homographies, strict=True)
    ):
        if homography is None:
            continue
        for person in observation.people:
            left, _, right, bottom = person.box
            feet = np.array([[(left + right) / 2, bottom]])
            measured[number, person.track_id] = convert(homography, feet)[0]
    return measured


def smooth_positions(measured: Track, fps: float) -> Track:
    """Average each position with the ones shortly before and after it."""
    smoothed = {}
    for key, position in measured.items():
        values = [position]
        for _, before, after in _pairs(measured, key, round(SMOOTHING_SECONDS * fps)):
            values += [before, after]
        smoothed[key] = np.mean(values, axis=0)
    return smoothed


def measure_velocities(measured: Track, fps: float) -> Track:
    """Return how fast each person moves along `x` and `y`, in meters per second.

    This is the slope of the straight line that fits the positions around each frame best
    (least squares). Comparing only two neighboring frames would turn a shake of 10
    centimeters into 2.5 meters per second. Someone seen too briefly is left out.
    """
    velocities = {}
    reach = round(VELOCITY_SECONDS * fps)
    for key in measured:
        pairs = _pairs(measured, key, reach)
        if not pairs or len(pairs) < reach / 2:
            continue
        # The least squares slope, in the short form it has when the points come in pairs.
        total = np.sum([step * (after - before) for step, before, after in pairs], axis=0)
        velocities[key] = total / (2 * sum(step**2 for step, _, _ in pairs)) * fps
    return velocities


def _pairs(
    measured: Track, key: tuple[int, int], reach: int
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """List a person's positions the same number of frames before and after a frame.

    Only in pairs, because using one side alone would pull a runner back or forward.
    """
    number, track_id = key
    pairs = []
    for step in range(1, reach + 1):
        before = measured.get((number - step, track_id))
        after = measured.get((number + step, track_id))
        if before is not None and after is not None:
            pairs.append((step, before, after))
    return pairs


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


def _ball_on_pitch(ball: BallPosition | None, homography: np.ndarray | None) -> Position | None:
    if ball is None or homography is None:
        return None
    return _to_pair(convert(homography, np.array([[ball.x, ball.y]]))[0])


def _to_pair(values: np.ndarray | None) -> tuple[float, float] | None:
    return None if values is None else (float(values[0]), float(values[1]))


def _pair_to_list(pair: tuple[float, float] | None) -> list[float] | None:
    return None if pair is None else [round(value, 2) for value in pair]


def _ball_to_dict(ball: BallPosition | None, position: Position | None) -> dict[str, Any] | None:
    if ball is None:
        return None
    return {
        "x": round(ball.x, 1),
        "y": round(ball.y, 1),
        "confidence": None if ball.confidence is None else round(ball.confidence, 3),
        "position": _pair_to_list(position),
    }


def _person_to_dict(person: Person) -> dict[str, Any]:
    return {
        "id": person.track_id,
        "role": person.role.value,
        "team": None if person.team is None else person.team.value,
        "box": [round(value, 1) for value in person.box],
        "confidence": round(person.confidence, 3),
        "position": _pair_to_list(person.position),
        "velocity": _pair_to_list(person.velocity),
        "marking": person.marking,
        "space": person.space,
        "speed": None if person.speed is None else round(person.speed, 2),
    }


def _opened_to_dict(space: OpenedSpace) -> dict[str, Any]:
    return {
        "defender": space.defender,
        "target": space.target,
        "runner": space.runner,
        "area": space.area,
    }
