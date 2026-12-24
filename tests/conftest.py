from pathlib import Path

import cv2
import numpy as np
import pytest

FRAME_COUNT = 10
GRASS = (40, 120, 40)


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    """A tiny plain green video, so tests need no downloads."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 25, (160, 96))
    for _ in range(FRAME_COUNT):
        writer.write(np.full((96, 160, 3), GRASS, dtype=np.uint8))
    writer.release()
    return path
