"""Command line: `football-analyzer download` and `football-analyzer track`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from football_analyzer.assets import PLAYER_MODEL, download_assets
from football_analyzer.pipeline import VideoError, annotate_video
from football_analyzer.tracking import YoloTracker

DATA_DIR = Path("data")


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="football-analyzer")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help=f"download the sample clip and model to {DATA_DIR}/")

    track = commands.add_parser("track", help="draw a box and an id on everyone in a video")
    track.add_argument("source", type=Path, help="input video")
    track.add_argument("target", type=Path, help="output video (.mp4)")
    track.add_argument("--weights", type=Path, default=DATA_DIR / PLAYER_MODEL)
    track.add_argument("--device", help="cpu, mps, or a GPU number such as 0 (default: automatic)")
    track.add_argument("--max-frames", type=positive_int, help="stop after this many frames")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "download":
        for path in download_assets(DATA_DIR):
            print(path)
        return 0

    if not args.source.is_file():
        print(f"error: no such video: {args.source}", file=sys.stderr)
        return 1
    if not args.weights.is_file():
        print(
            f"error: no model at {args.weights}. Run `football-analyzer download` first.",
            file=sys.stderr,
        )
        return 1
    if args.source.resolve() == args.target.resolve():
        print("error: the output would overwrite the input video", file=sys.stderr)
        return 1
    try:
        summary = annotate_video(
            args.source, args.target, YoloTracker(args.weights, args.device), args.max_frames
        )
    except VideoError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"Saved {args.target}")
    print(f"Frames: {summary.frames}")
    print(f"People per frame: {summary.people_per_frame:.1f}")
    print(f"Frames with the ball: {summary.frames_with_ball}")
    print(f"Track ids used: {summary.track_ids}")
    return 0
