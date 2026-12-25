"""The live source with cameras that are only drawn: pairing, skipping, a camera that drops out."""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/app"), str(ROOT / "tests")]
import live  # noqa: E402
import make_replay as M  # noqa: E402
import server  # noqa: E402

SIZE = {"overhead": (192, 108), "side": (128, 72)}


class Fake:
    """Gives numbered pictures at `fps`; stops giving any between `gone` seconds."""
    def __init__(self, size, fps=50, gone=(9, 9), start=None):
        self.size, self.fps, self.gone, self.n = size, fps, gone, 0
        self.start = start if start is not None else time.monotonic()

    def read(self):
        time.sleep(1 / self.fps)
        self.n += 1
        if self.gone[0] <= time.monotonic() - self.start < self.gone[1]:
            return False, None
        return True, np.full((self.size[1], self.size[0], 3), self.n % 256, np.uint8)

    def release(self):
        pass


@pytest.fixture
def calibration(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({k: {"size": SIZE[k], "homography": M.homography(cam).tolist()}
                                for k, cam in (("overhead", M.OVERHEAD), ("side", M.SIDE))}))
    return path


def look(source, seconds):
    frames, end = [], time.monotonic() + seconds
    for frame in source.frames():
        frames.append((frame, source.problem))
        if time.monotonic() > end:
            break
    return frames


def test_pictures_come_in_order_with_their_side_view(calibration):
    source = live.LiveCameras((0, 1), calibration, lambda name, size: Fake(size))
    got = [f for f, _ in look(source, 1.0) if f]
    assert len(got) > 20 and [f.n for f in got] == list(range(len(got)))
    assert all(a.t < b.t for a, b in zip(got, got[1:]))
    assert got[-1].overhead.shape == (108, 192, 3) and sum(f.side is None for f in got) <= 2


def test_a_slow_reader_skips_pictures_and_stays_up_to_date(calibration):
    source = live.LiveCameras((0, 1), calibration, lambda name, size: Fake(size))
    began, behind = time.monotonic(), []
    for frame in source.frames():
        behind.append(time.monotonic() - began - frame.t if frame else 0)
        time.sleep(0.15)
        if len(behind) == 8:
            break
    print("seconds behind:", [round(b, 3) for b in behind])
    assert max(behind[1:]) < 0.1


def test_a_lost_camera_is_named_and_comes_back(calibration):
    start = time.monotonic()
    source = live.LiveCameras((0, 1), calibration, lambda name, size: Fake(size, gone=(0.4, 1.0) if name == 1 else (9, 9), start=start))
    seen = look(source, 2.2)
    said = [p for _, p in seen]
    assert "The side camera gives no picture" in said and said[-1] is None
    lost = [f for f, p in seen if f and p == "The side camera gives no picture"]
    assert lost and lost[-1].side is None                       # an old side picture is never passed off as new
    assert seen[-1][0].side is not None


def test_a_picture_of_another_size_is_refused(calibration):
    source = live.LiveCameras((0, 1), calibration, lambda name, size: Fake((64, 48)))
    frames = look(source, 0.3)
    assert [f for f, _ in frames] == [None] * len(frames)
    assert "calibrated at 192 x 108" in frames[-1][1]


def test_calibration_needs_both_cameras(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"overhead": {"size": [10, 10], "homography": np.eye(3).tolist()}}))
    with pytest.raises(SystemExit, match="both cameras"):
        live.LiveCameras((0, 1), path)


def test_the_screen_shows_the_problem_and_n_starts_a_new_table(calibration):
    class Blind:
        label = None

        def detect(self, frame):
            return []

        def read_stacks(self, frame, places, crops):
            return []
    start = time.monotonic()
    source = live.LiveCameras((0, 1), calibration, lambda name, size: Fake(size, gone=(0.5, 9) if name == 0 else (9, 9), start=start))
    engine = server.Engine(source, Blind(), find_hands=True)
    old = engine.ledger
    engine.actions.append("table")
    job = threading.Thread(target=engine.run, daemon=True)
    job.start()
    time.sleep(1.4)
    engine.stopping = True
    job.join(2)
    assert not job.is_alive() and engine.count > 5 and engine.ledger is not old
    assert "The overhead camera gives no picture" in json.loads(engine.state)["notes"]
