import json

import numpy as np
import pytest

from football_analyzer.analysis import (
    FrameObservation,
    Track,
    VideoInfo,
    analyze_clip,
    decide_roles,
    goalkeeper_teams,
    measure_positions,
    measure_velocities,
    smooth_positions,
)
from football_analyzer.ball import BallCandidate
from football_analyzer.pitch import LENGTH, PITCH_POINTS, WIDTH, PitchPoint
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
    assert last["ball"] == {"x": 50, "y": 150, "confidence": 0.8, "position": None}
    assert last["people"][0] == {
        "id": 1,
        "role": "player",
        "team": "A",
        "box": [0, 100, 20, 160],
        "confidence": 0.9,
        "position": None,
        "velocity": None,
        "marking": None,
        "space": None,
        "speed": None,
    }
    assert [someone["team"] for someone in last["people"]] == ["A", "B", None]


def test_missing_ball_is_null_in_the_json():
    data = analyze_clip(VIDEO, [seen(person(1))]).to_dict()
    assert data["frames"][0]["ball"] is None


TEN_PIXELS_PER_METER = np.diag([0.1, 0.1, 1.0])


def moving(xs: list[float]) -> Track:
    """Measured positions of one person whose box is at these places, one per frame."""
    frames = [seen(person(1, x=x)) for x in xs]
    return measure_positions(frames, [TEN_PIXELS_PER_METER] * len(frames))


def test_position_is_the_feet_in_meters():
    # The box is 20 pixels wide and ends at y=160, so the feet are at (310, 160).
    assert moving([300])[0, 1] == pytest.approx((31, 16))


def test_position_is_unknown_when_the_pitch_is_not_recognized():
    measured = measure_positions([seen(person(1))] * 2, [TEN_PIXELS_PER_METER, None])
    assert set(measured) == {(0, 1)}


def test_shaking_is_smoothed():
    shaking = moving([310 if number % 2 else 290 for number in range(21)])
    assert smooth_positions(shaking, fps=25)[10, 1] == pytest.approx((31, 16), abs=0.1)


def test_smoothing_does_not_hold_back_a_runner_even_at_the_ends():
    running = moving([10 * number for number in range(20)])
    smoothed = smooth_positions(running, fps=25)
    assert [smoothed[number, 1][0] for number in range(20)] == pytest.approx(
        [number + 1 for number in range(20)]
    )


def test_velocity_has_the_right_size_and_direction():
    # 2 pixels to the left per frame is 0.2 meters, 25 times a second.
    velocities = measure_velocities(moving([500 - 2 * number for number in range(30)]), fps=25)
    assert velocities[15, 1] == pytest.approx((-5, 0))


def test_shaking_does_not_look_like_running():
    shaking = moving([302 if number % 2 else 300 for number in range(30)])
    assert np.linalg.norm(measure_velocities(shaking, fps=25)[15, 1]) < 0.5


def test_velocity_is_unknown_at_the_ends_and_for_a_brief_sighting():
    assert set(measure_velocities(moving([300] * 30), fps=25)) == {(n, 1) for n in range(5, 25)}
    assert measure_velocities(moving([300] * 5), fps=25) == {}


def on_pitch(people: list[TrackedPerson], colors: dict[int, np.ndarray]) -> FrameObservation:
    """A frame that shows the 4 corners of the pitch, at ten pixels per meter."""
    corners = [(0.0, 0.0), (0.0, WIDTH), (LENGTH, 0.0), (LENGTH, WIDTH)]
    points = [PitchPoint(PITCH_POINTS.index((x, y)), x * 10, y * 10, 1.0) for x, y in corners]
    return FrameObservation(people, colors, [], points)


def test_hidden_player_keeps_one_id_in_the_result():
    before = on_pitch([person(1, x=300), person(2, x=500)], {})
    after = on_pitch([person(1, x=300), person(7, x=510)], {})
    result = analyze_clip(VIDEO, [before] * 5 + [on_pitch([], {})] * 5 + [after] * 5)
    assert [p.track_id for p in result.frames[-1].people] == [1, 2]


def test_ids_swapped_between_the_teams_are_swapped_back():
    others = [person(3, x=700), person(4, x=100)]
    shirts = {3: WHITE, 4: BLUE}
    # Player 1 in white stands left of player 2 in blue, and then the tracker swaps them.
    before = on_pitch([person(1, x=300), person(2, x=320), *others], {1: WHITE, 2: BLUE} | shirts)
    after = on_pitch([person(2, x=300), person(1, x=320), *others], {2: WHITE, 1: BLUE} | shirts)

    result = analyze_clip(VIDEO, [before] * 60 + [after] * 50)

    for frame in (result.frames[0], result.frames[-1]):
        found = [(p.track_id, p.team, p.box[0]) for p in frame.people[:2]]
        assert found == [(1, Team.A, 300), (2, Team.B, 320)]


def test_players_get_space_and_a_brief_false_detection_takes_none():
    shirts = {1: WHITE, 2: BLUE}
    frame = on_pitch([person(1, x=300), person(2, x=600)], shirts)
    false = on_pitch([person(1, x=300), person(2, x=600), person(3, x=310)], shirts | {3: BLUE})

    result = analyze_clip(VIDEO, [frame] * 40 + [false] * 5)

    before, after = result.frames[20].people, result.frames[-1].people
    assert before[0].space is not None
    assert [someone.space for someone in after] == [before[0].space, before[1].space, None]


def test_space_is_unknown_when_the_pitch_is_not_recognized():
    result = analyze_clip(VIDEO, [seen(person(1), person(2, x=300))] * 40)
    assert result.frames[20].people[0].space is None
    assert result.frames[20].control == {}
