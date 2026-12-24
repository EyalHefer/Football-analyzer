"""Draw the analysis of a frame on top of it."""

import cv2
import numpy as np

from football_analyzer.analysis import FrameAnalysis, Person
from football_analyzer.teams import Team
from football_analyzer.tracking import Role

# OpenCV colors are (blue, green, red).
COLOR_BY_TEAM = {Team.A: (60, 60, 255), Team.B: (255, 191, 0)}
REFEREE_COLOR = (0, 215, 255)
UNKNOWN_COLOR = (170, 170, 170)
BALL_COLOR = (255, 255, 255)
BALL_RADIUS = 14


def person_color(person: Person) -> tuple[int, int, int]:
    if person.role is Role.REFEREE:
        return REFEREE_COLOR
    return UNKNOWN_COLOR if person.team is None else COLOR_BY_TEAM[person.team]


def draw_frame(frame: np.ndarray, analysis: FrameAnalysis) -> np.ndarray:
    """Return a copy of the frame with a box and id per person, and a circle on the ball.

    The circle is thick where the ball was detected and thin where it was filled in.
    """
    canvas = frame.copy()
    for person in analysis.people:
        left, top, right, bottom = (round(value) for value in person.box)
        color = person_color(person)
        cv2.rectangle(canvas, (left, top), (right, bottom), color, thickness=2)
        label = str(person.track_id)
        if person.role is Role.GOALKEEPER:
            label += " GK"
        position = (left, max(top - 6, 12))
        cv2.putText(canvas, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    if analysis.ball is not None:
        center = (round(analysis.ball.x), round(analysis.ball.y))
        thickness = 1 if analysis.ball.confidence is None else 3
        cv2.circle(canvas, center, BALL_RADIUS, BALL_COLOR, thickness, cv2.LINE_AA)
    return canvas
