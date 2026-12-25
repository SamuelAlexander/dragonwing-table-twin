"""The last 20 seconds, and the director that decides what the screen shows.

live -> an alert is marked while the moment finishes -> rewind at half speed from 1.5 s before
it happened -> hold on the moment -> live again. The table is watched all the while: a second
alert waits its turn.
"""
import math
from collections import deque
from dataclasses import dataclass, field

from picture import hindsight

KEEP_S = 20.0
FINISH_S = 1.5                      # an alert is shown live this long before the rewind
LEAD_S = 1.5                        # the rewind starts this long before the moment
SPEED = 0.5
HOLD_S = 3.5


@dataclass
class Shot:
    """One frame as the screen would show it: a JPEG and the drawn table."""
    t: float
    jpeg: bytes
    picture: dict
    side: bytes = None              # the side camera's JPEG
    hands: list = field(default_factory=list)       # and arms, as discs in mm


class Buffer:
    def __init__(self, seconds=KEEP_S):
        self.seconds = seconds
        self.shots = deque()

    def add(self, shot):
        self.shots.append(shot)
        while self.shots[0].t < shot.t - self.seconds:
            self.shots.popleft()

    def between(self, t0, t1):
        return [s for s in self.shots if t0 - 1e-6 <= s.t <= t1 + 1e-6]

    def at(self, t):
        """The newest frame that is not later than t."""
        return next((s for s in reversed(self.shots) if s.t <= t + 1e-6), None)

    def clear(self, t, x, y, room, back):
        """The newest frame up to `back` seconds before t with no hand within `room` mm of x, y; else the one at t."""
        for s in reversed(self.shots):
            if t - back <= s.t <= t + 1e-6 and all(math.hypot(h["x"] - x, h["y"] - y) > h["r"] + room for h in s.hands):
                return s
        return self.at(t)


@dataclass
class Clip:
    """One alert, kept for as long as it is the last one."""
    event: dict
    words: dict
    shots: list
    hold: int                       # index of the shot at t_event
    timeline: dict = field(default_factory=dict)
    close: list = field(default_factory=list)       # before and after: (words, JPEG)


def make_clip(buffer, event, words, cutoff, final):
    """Call when the alert is raised. `event["place"]` says where its object lies."""
    t_event, t_raised = event["t_event"], event["t_raised"]
    shots = buffer.between(t_event - LEAD_S, t_event)
    if not shots:                   # older than the buffer: start with what is left
        shots = list(buffer.shots)[:1]
    shots = [Shot(s.t, s.jpeg, p, s.side) for s, p in zip(shots, hindsight(shots, event, final))]
    start = t_event - LEAD_S
    first = cutoff if event["type"] == "late_bet" and t_raised - cutoff < KEEP_S else None
    if first is not None:
        start = min(start, first)
    return Clip(event, words, shots, len(shots) - 1,
                {"start": start - 0.3, "end": t_raised + 0.2, "first_card": first, "event": t_event, "alert": t_raised})


class Director:
    """`now` is any clock in seconds that runs at the speed of the screen."""

    def __init__(self):
        self.mode = "live"
        self.since = 0.0
        self.clip = self.last = None
        self.waiting = deque(maxlen=5)
        self.live = None

    def add(self, shot):
        self.live = shot

    def alert(self, clip, now):
        self.last = clip
        self.waiting.append(clip)
        if self.mode == "live":
            self.next(now)

    def next(self, now):
        """The oldest alert not shown yet, or back to live."""
        self.clip = self.waiting.popleft() if self.waiting else None
        self.go("alert" if self.clip else "live", now)

    def go(self, mode, now):
        self.mode, self.since = mode, now

    def replay(self, now):
        if self.last:
            self.waiting.clear()
            self.clip = self.last
            self.go("rewind", now)

    def back_to_live(self, now):
        self.waiting.clear()
        self.clip = None
        self.go("live", now)

    def tick(self, now):
        """(shot, mode, clip) for the screen right now."""
        spent = now - self.since
        if self.mode == "alert" and spent >= FINISH_S:
            self.go("rewind", now)
            spent = 0.0
        if self.mode == "rewind":
            clip = self.clip
            t = clip.shots[0].t + spent * SPEED
            if t < clip.shots[clip.hold].t:
                return next(s for s in reversed(clip.shots) if s.t <= t + 1e-6), "rewind", clip
            self.go("hold", now)
            spent = 0.0
        if self.mode == "hold":
            if spent < HOLD_S:
                return self.clip.shots[self.clip.hold], "hold", self.clip
            self.next(now)
        return self.live, self.mode, self.clip
