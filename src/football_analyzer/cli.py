"""Command line: `football-analyzer download` and `football-analyzer analyze`."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from football_analyzer.analysis import ClipAnalysis
from football_analyzer.assets import BALL_MODEL, PITCH_MODEL, PLAYER_MODEL, download_assets
from football_analyzer.ball import YoloBallDetector
from football_analyzer.pipeline import VideoError, analyze_video, render_video
from football_analyzer.pitch import YoloPitchDetector
from football_analyzer.tracking import YoloPersonTracker

DATA_DIR = Path("data")
ANALYSIS_FILE = "analysis.json"
VIDEO_FILE = "annotated.mp4"


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="football-analyzer")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help=f"download the sample clip and models to {DATA_DIR}/")

    analyze = commands.add_parser("analyze", help="find the players, teams and ball in a video")
    analyze.add_argument("source", type=Path, help="input video")
    analyze.add_argument(
        "output_dir", type=Path, help=f"folder for {ANALYSIS_FILE} and {VIDEO_FILE}"
    )
    analyze.add_argument("--player-weights", type=Path, default=DATA_DIR / PLAYER_MODEL)
    analyze.add_argument("--ball-weights", type=Path, default=DATA_DIR / BALL_MODEL)
    analyze.add_argument("--pitch-weights", type=Path, default=DATA_DIR / PITCH_MODEL)
    analyze.add_argument(
        "--device", help="cpu, mps, or a GPU number such as 0 (default: automatic)"
    )
    analyze.add_argument("--max-frames", type=positive_int, help="stop after this many frames")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "download":
        for path in download_assets(DATA_DIR):
            print(path)
        return 0

    video_path = args.output_dir / VIDEO_FILE
    if not args.source.is_file():
        return fail(f"no such video: {args.source}")
    for weights in (args.player_weights, args.ball_weights, args.pitch_weights):
        if not weights.is_file():
            return fail(f"no model at {weights}. Run `football-analyzer download` first.")
    if args.source.resolve() == video_path.resolve():
        return fail("the output would overwrite the input video")

    try:
        analysis = analyze_video(
            args.source,
            YoloPersonTracker(args.player_weights, args.device),
            YoloBallDetector(args.ball_weights, args.device),
            YoloPitchDetector(args.pitch_weights, args.device),
            args.max_frames,
        )
        # Saved first, so that a problem while drawing doesn't lose the slow part.
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / ANALYSIS_FILE).write_text(json.dumps(analysis.to_dict()))
        render_video(args.source, video_path, analysis)
    except VideoError as error:
        return fail(str(error))

    print(summarize(analysis))
    print(f"Saved {args.output_dir / ANALYSIS_FILE} and {video_path}")
    return 0


def summarize(analysis: ClipAnalysis) -> str:
    balls = [frame.ball for frame in analysis.frames if frame.ball is not None]
    detected = sum(ball.confidence is not None for ball in balls)
    people = [person for frame in analysis.frames for person in frame.people]
    on_map = sum(frame.to_pitch is not None for frame in analysis.frames)
    lines = [
        f"Frames: {len(analysis.frames)}",
        f"Ball: detected in {detected} frames, filled in between them in {len(balls) - detected}",
        f"Pitch: recognized in {on_map} frames",
        f"People per frame: {len(people) / len(analysis.frames):.1f}",
        f"Track ids used: {len({person.track_id for person in people})}",
    ]
    for team, color in analysis.shirt_color_by_team.items():
        lines.append(f"Team {team.value} shirt color: {color}")
    return "\n".join(lines)


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1
