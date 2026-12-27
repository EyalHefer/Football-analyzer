import json
from pathlib import Path

import pytest

from football_analyzer.ball import BallCandidate, BallPosition, choose_ball_path

FPS = 25
WIDTH = 1920
SAVED_CANDIDATES = Path(__file__).parent / "data" / "sample_clip_ball_candidates.json"


def rolling_ball(frames: int) -> list[list[BallCandidate]]:
    """A ball that moves 10 pixels right in every frame."""
    return [[BallCandidate(100 + 10 * frame, 500, 0.8)] for frame in range(frames)]


def choose(candidates: list[list[BallCandidate]]) -> list[BallPosition | None]:
    return choose_ball_path(candidates, FPS, WIDTH)


def test_clear_ball_is_kept_in_every_frame():
    assert choose(rolling_ball(20)) == [
        BallPosition(100 + 10 * frame, 500, 0.8) for frame in range(20)
    ]


def test_far_away_lookalike_is_ignored_even_when_it_looks_more_like_a_ball():
    candidates = rolling_ball(20)
    candidates[10].append(BallCandidate(1500, 200, 0.95))

    position = choose(candidates)[10]

    assert position == BallPosition(200, 500, 0.8)


def test_lookalike_is_not_used_when_the_ball_is_hidden():
    candidates = rolling_ball(20)
    candidates[10] = [BallCandidate(1500, 200, 0.95)]

    position = choose(candidates)[10]

    assert position == BallPosition(200, 500, confidence=None)


def test_short_gap_is_filled_on_a_straight_line():
    candidates = rolling_ball(20)
    for frame in (8, 9, 10):
        candidates[frame] = []

    positions = choose(candidates)

    assert positions[8:11] == [BallPosition(x, 500, None) for x in (180, 190, 200)]


def test_long_gap_is_left_empty():
    candidates = rolling_ball(60)
    for frame in range(20, 40):
        candidates[frame] = []

    positions = choose(candidates)

    assert positions[19] is not None
    assert positions[20:40] == [None] * 20
    assert positions[40] is not None


def test_ball_is_not_guessed_before_the_first_or_after_the_last_detection():
    positions = choose([[], [], *rolling_ball(10), [], []])

    assert positions[:2] == [None, None]
    assert positions[-2:] == [None, None]


def test_brief_sighting_far_from_any_other_is_a_false_alarm():
    candidates: list[list[BallCandidate]] = [[] for _ in range(60)]
    candidates[30] = [BallCandidate(300, 450, 0.9)]

    assert choose(candidates) == [None] * 60


@pytest.mark.parametrize("frames", [0, 5])
def test_clip_without_any_candidate(frames: int):
    assert choose([[] for _ in range(frames)]) == [None] * frames


# Positions checked by eye on the video: the goalkeeper has the ball, then a long pass.
@pytest.mark.parametrize(
    ("frame", "x", "y"),
    [(0, 228, 419), (38, 349, 443), (70, 402, 460), (107, 543, 431), (113, 681, 394)]
    + [(133, 1068, 323), (149, 1277, 340)],
)
def test_real_model_output_from_the_sample_clip(frame: int, x: float, y: float):
    """Regression test on saved model output, including its real mistakes.

    Frames 38, 107 and 113 also contain a confident false detection, and in frame 133
    the only detection is a false one.
    """
    saved = json.loads(SAVED_CANDIDATES.read_text())
    positions = choose([[BallCandidate(*values) for values in frame] for frame in saved])

    assert None not in positions
    position = positions[frame]
    assert position is not None
    assert (position.x, position.y) == pytest.approx((x, y), abs=5)
