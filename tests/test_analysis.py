import json

import numpy as np

from football_analyzer.analysis import (
    FrameObservation,
    VideoInfo,
    analyze_clip,
    decide_roles,
    goalkeeper_teams,
)
from football_analyzer.ball import BallCandidate
from football_analyzer.teams import Team
from football_analyzer.tracking import Role, TrackedPerson

VIDEO = VideoInfo("clip.mp4", width=1920, height=1080, fps=25)
WHITE = np.array([250, 128, 128], dtype=np.float32)
BLUE = np.array([60, 140, 90], dtype=np.float32)


def person(track_id: int, x: float = 0, role: Role = Role.PLAYER) -> TrackedPerson:
    return TrackedPerson(track_id, role, (x, 100, x + 20, 160), 0.9)


def seen(*people: TrackedPerson) -> FrameObservation:
    return FrameObservation(list(people), {}, [])


def test_role_is_the_most_common_one():
    frames = [seen(person(1, role=Role.REFEREE))] * 3 + [seen(person(1))]
    assert decide_roles(frames) == {1: Role.REFEREE}


def test_goalkeeper_mostly_mistaken_for_a_player_is_still_a_goalkeeper():
    frames = [seen(person(1, role=Role.GOALKEEPER))] * 2 + [seen(person(1))] * 8
    assert decide_roles(frames) == {1: Role.GOALKEEPER}


def test_single_goalkeeper_mistake_does_not_change_a_player():
    frames = [seen(person(1, role=Role.GOALKEEPER))] + [seen(person(1))] * 20
    assert decide_roles(frames) == {1: Role.PLAYER}


def test_goalkeeper_joins_the_team_that_stands_closer():
    frame = seen(person(1, x=0, role=Role.GOALKEEPER), person(2, x=200), person(3, x=900))
    teams = {2: Team.B, 3: Team.A}
    assert goalkeeper_teams([frame], decide_roles([frame]), teams) == {1: Team.B}


def test_goalkeeper_team_is_unknown_when_only_one_team_is_visible():
    frame = seen(person(1, role=Role.GOALKEEPER), person(2, x=200))
    assert goalkeeper_teams([frame], decide_roles([frame]), {2: Team.B}) == {}


def test_result_can_be_saved_as_json():
    people = [person(1), person(2, x=300), person(3, x=600, role=Role.REFEREE)]
    observation = FrameObservation(people, {1: WHITE, 2: BLUE}, [BallCandidate(50, 150, 0.8)])

    data = json.loads(json.dumps(analyze_clip(VIDEO, [observation] * 10).to_dict()))

    assert data["video"] == {"name": "clip.mp4", "width": 1920, "height": 1080, "fps": 25}
    assert set(data["teams"]) == {"A", "B"}
    assert len(data["frames"]) == 10
    last = data["frames"][9]
    assert (last["frame"], last["time"]) == (9, 0.36)
    assert last["ball"] == {"x": 50, "y": 150, "confidence": 0.8}
    assert last["people"][0] == {
        "id": 1,
        "role": "player",
        "team": "A",
        "box": [0, 100, 20, 160],
        "confidence": 0.9,
    }
    assert [someone["team"] for someone in last["people"]] == ["A", "B", None]


def test_missing_ball_is_null_in_the_json():
    data = analyze_clip(VIDEO, [seen(person(1))]).to_dict()
    assert data["frames"][0]["ball"] is None
