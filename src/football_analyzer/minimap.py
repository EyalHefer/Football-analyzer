"""Draw a small top-down map of the pitch in the corner of a frame."""

import cv2
import numpy as np

from football_analyzer.analysis import FrameAnalysis
from football_analyzer.pitch import (
    CIRCLE_RADIUS,
    GOAL_AREA_LENGTH,
    GOAL_AREA_WIDTH,
    LENGTH,
    PENALTY_AREA_LENGTH,
    PENALTY_AREA_WIDTH,
    WIDTH,
)
from football_analyzer.rendering import (
    BALL_COLOR,
    COLOR_BY_TEAM,
    OPENED_COLOR,
    OPENED_STRENGTH,
    marked_people,
    person_color,
    place_in_one_second,
)

MAP_SHARE = 0.22  # of the frame's width
BORDER = 3.0  # meters of grass shown around the pitch; people further away are left out
GRASS = (70, 120, 60)
UNSEEN_GRASS = (40, 60, 35)
LINE = (200, 200, 200)
CONTROL_STRENGTH = 0.35  # how much of a team's color is mixed into the grass it controls


def add_minimap(frame: np.ndarray, analysis: FrameAnalysis) -> None:
    """Draw the map on the top left corner of the frame itself."""
    height, width = frame.shape[:2]
    minimap = draw_minimap(analysis, (width, height), round(width * MAP_SHARE))
    if minimap is not None:
        frame[: minimap.shape[0], : minimap.shape[1]] = minimap


def draw_minimap(
    analysis: FrameAnalysis, frame_size: tuple[int, int], map_width: int
) -> np.ndarray | None:
    """Return the map as a picture, or None if this frame couldn't be placed on the pitch.

    The part of the pitch that the camera doesn't show is darker: nobody is drawn there
    because we can't see it, not because it is empty. Grass in a team's color is controlled
    by that team, and plain grass is contested. Yellow is space that a defender left open.
    """
    if analysis.to_pitch is None:
        return None
    scale = map_width / (LENGTH + 2 * BORDER)  # pixels per meter
    map_height = round((WIDTH + 2 * BORDER) * scale)

    def pixel(x: float, y: float) -> tuple[int, int]:
        return round((x + BORDER) * scale), round((y + BORDER) * scale)

    # Lay a fully white frame on the map. Where it lands is what the camera shows.
    to_map = np.array([[scale, 0, BORDER * scale], [0, scale, BORDER * scale], [0, 0, 1]])
    white = np.full((frame_size[1], frame_size[0]), 255, dtype=np.uint8)
    visible = cv2.warpPerspective(white, to_map @ analysis.to_pitch, (map_width, map_height))
    canvas = np.full((map_height, map_width, 3), UNSEEN_GRASS, dtype=np.uint8)
    canvas[visible > 127] = GRASS
    # Which square of the pitch is under each pixel of the map.
    columns = np.floor(np.arange(map_width) / scale - BORDER).astype(int)
    rows = np.floor(np.arange(map_height) / scale - BORDER).astype(int)
    on_pitch = (rows[:, None] >= 0) & (rows[:, None] < WIDTH) & (columns >= 0) & (columns < LENGTH)
    layers = [
        (squares, CONTROL_STRENGTH, COLOR_BY_TEAM[team])
        for team, squares in analysis.control.items()
    ] + [(space.squares, OPENED_STRENGTH, OPENED_COLOR) for space in analysis.opened]
    for squares, strength, team_color in layers:
        height, width = squares.shape
        under = squares[rows.clip(0, height - 1)[:, None], columns.clip(0, width - 1)]
        mixed = np.array(GRASS) + strength * np.subtract(team_color, GRASS)
        canvas[under & on_pitch] = mixed.astype(np.uint8)

    middle = WIDTH / 2
    boxes = [(0.0, 0.0, LENGTH, WIDTH)]
    for depth, across in [
        (PENALTY_AREA_LENGTH, PENALTY_AREA_WIDTH),
        (GOAL_AREA_LENGTH, GOAL_AREA_WIDTH),
    ]:
        far, near = middle - across / 2, middle + across / 2
        boxes += [(0.0, far, depth, near), (LENGTH - depth, far, LENGTH, near)]
    for left, top, right, bottom in boxes:
        cv2.rectangle(canvas, pixel(left, top), pixel(right, bottom), LINE, 1)
    cv2.line(canvas, pixel(LENGTH / 2, 0), pixel(LENGTH / 2, WIDTH), LINE, 1)
    cv2.circle(
        canvas, pixel(LENGTH / 2, middle), round(CIRCLE_RADIUS * scale), LINE, 1, cv2.LINE_AA
    )

    radius = max(2, round(1.2 * scale))
    for defender, opponent in marked_people(analysis):
        if defender.position is not None and opponent.position is not None:
            ends = pixel(*defender.position), pixel(*opponent.position)
            cv2.line(canvas, *ends, person_color(defender), 2, cv2.LINE_AA)
    for person in analysis.people:
        if person.position is not None and _is_near_pitch(person.position):
            center, color = pixel(*person.position), person_color(person)
            cv2.circle(canvas, center, radius, color, -1, cv2.LINE_AA)
            target = place_in_one_second(person)
            if target is not None:
                cv2.arrowedLine(
                    canvas, center, pixel(*target), color, 2, cv2.LINE_AA, tipLength=0.3
                )
    if analysis.ball_position is not None and _is_near_pitch(analysis.ball_position):
        cv2.circle(
            canvas, pixel(*analysis.ball_position), max(2, radius // 2), BALL_COLOR, -1, cv2.LINE_AA
        )
    return canvas


def _is_near_pitch(position: tuple[float, float]) -> bool:
    x, y = position
    return -BORDER <= x <= LENGTH + BORDER and -BORDER <= y <= WIDTH + BORDER
