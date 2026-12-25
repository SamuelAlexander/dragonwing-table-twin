"""The two cameras, live: the newest picture from above with the side picture taken nearest to it.

    python scripts/app/live.py --cameras 0 1 --snap DIR         # stills to calibrate on (observe.py)
    python scripts/app/server.py --live --cameras 0 1 --calibration calibration.json --models runs

A camera is a number, a /dev/video path or a video file. A slow computer skips pictures, it never falls behind.
A camera that drops out is opened again every second, and the screen says so meanwhile.
"""
import argparse
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from observe import Frame, load_calibration

APART_S = 0.10              # pictures further apart than this don't belong together
LOST_S = 1.0                # no new picture for this long: the camera is gone


def open_camera(name, size, fps=30):
    """MJPG is asked for before the size: without it USB webcams drop to about 10 pictures a second."""
    camera = cv2.VideoCapture(int(name) if str(name).isdigit() else str(name))
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    for what, value in ((cv2.CAP_PROP_FRAME_WIDTH, size[0]), (cv2.CAP_PROP_FRAME_HEIGHT, size[1]), (cv2.CAP_PROP_FPS, fps)):
        camera.set(what, value)
    return camera


class Camera(threading.Thread):
    """Reads one camera as fast as it delivers and keeps its last few pictures."""

    def __init__(self, name, size, opener=open_camera, clock=time.monotonic):
        super().__init__(daemon=True)
        self.source, self.size, self.opener, self.clock = name, tuple(size), opener, clock
        self.shots = deque(maxlen=8)                    # (seconds, picture, the board's boxes)
        self.news = threading.Condition()
        self.stopping, self.problem = False, "is not open yet"
        self.last = clock()

    def run(self):
        while not self.stopping:
            camera = self.opener(self.source, self.size)
            while not self.stopping:
                ok, picture = camera.read()
                now = getattr(camera, "taken", None) or self.clock()     # the board knows when it was taken
                if not ok:
                    self.problem = "gives no picture"
                    break
                h, w = picture.shape[:2]
                if (w, h) != self.size:
                    self.problem = f"gives {w} x {h}, but was calibrated at {self.size[0]} x {self.size[1]}"
                    break
                with self.news:
                    self.problem, self.last = None, now
                    self.shots.append((now, picture, getattr(camera, "boxes", None)))
                    self.news.notify_all()
            camera.release()
            for _ in range(10):
                if not self.stopping:
                    time.sleep(0.1)

    def trouble(self):
        """What is wrong with it now, or None. A read that hangs counts too."""
        return self.problem or ("gives no picture" if self.clock() - self.last > LOST_S else None)

    def newer(self, than, wait):
        """The newest of `shots` after `than`, or None when none comes within `wait` seconds."""
        with self.news:
            self.news.wait_for(lambda: self.shots and self.shots[-1][0] > than, wait)
            return self.shots[-1] if self.shots and self.shots[-1][0] > than else None

    def nearest(self, t):
        with self.news:
            best = min(self.shots, key=lambda s: abs(s[0] - t), default=None)
        return best[1] if best and abs(best[0] - t) <= APART_S else None


class LiveCameras:
    """A source for server.Engine. frames() gives None when there is nothing new, so that the screen can say why."""
    live, label, note, fps = True, "Live", None, 30.0

    def __init__(self, names, calibration, opener=open_camera):
        self.views = load_calibration(calibration)
        if set(self.views) != {"overhead", "side"}:
            raise SystemExit(f"{calibration} needs both cameras, overhead and side")
        self.cameras = {k: Camera(name, self.views[k].size, opener) for k, name in zip(("overhead", "side"), names)}

    @property
    def problem(self):
        wrong = [f"The {k} camera {c.trouble()}" for k, c in self.cameras.items() if c.trouble()]
        return ". ".join(wrong) or None

    def frames(self):
        for camera in self.cameras.values():
            camera.start()
        top, side = self.cameras["overhead"], self.cameras["side"]
        start = last = time.monotonic()
        n = 0
        try:
            while True:
                shot = top.newer(last, 0.5)
                if shot is None:
                    yield None
                    continue
                last, picture, boxes = shot
                yield Frame(n, last - start, picture.copy(), side.nearest(last), boxes=boxes)
                n += 1
        finally:
            self.stop()

    def stop(self):
        for camera in self.cameras.values():
            camera.stopping = True
        for camera in self.cameras.values():
            camera.join(3)                              # it closes its camera; the board's NPU needs that before we exit


def main():
    ap = argparse.ArgumentParser(description="Save one still from each camera, to calibrate on.")
    ap.add_argument("--cameras", nargs=2, required=True, metavar=("OVERHEAD", "SIDE"))
    ap.add_argument("--snap", type=Path, required=True, metavar="DIR")
    ap.add_argument("--sizes", nargs=2, default=["1920x1080", "1280x720"], metavar=("OVERHEAD", "SIDE"))
    a = ap.parse_args()
    a.snap.mkdir(parents=True, exist_ok=True)
    for k, name, size in zip(("overhead", "side"), a.cameras, a.sizes):
        camera = open_camera(name, tuple(map(int, size.split("x"))))
        shots = [camera.read() for _ in range(30)]      # the first ones are dark until the exposure settles
        camera.release()
        if not shots[-1][0]:
            raise SystemExit(f"the {k} camera ({name}) gives no picture")
        h, w = shots[-1][1].shape[:2]
        cv2.imwrite(str(a.snap / f"{k}.png"), shots[-1][1])
        print(f"{a.snap / k}.png  {w} x {h}" + ("" if f"{w}x{h}" == size else f"  (asked for {size})"))


if __name__ == "__main__":
    main()
