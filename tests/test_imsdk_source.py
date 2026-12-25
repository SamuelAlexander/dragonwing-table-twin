"""The board's source without a board: joining by time stamp, box coordinates, labels, the stack reader as ONNX."""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/app"), str(ROOT / "scripts/board"), str(ROOT / "scripts"), str(ROOT / "tests")]
import imsdk_meta as meta  # noqa: E402
import imsdk_source as board  # noqa: E402
import make_replay as M  # noqa: E402
import observe  # noqa: E402
import server  # noqa: E402

SPARE = Path(os.environ.get("TABLE_TWIN_WORK", "work"))   # big files that are not in the repo: a trained reader and a rendered round


# ---- joining

def joined(pictures, boxes):
    lost = Counter()
    pairs = list(board.join(((t, f"picture {t}") for t in pictures), ((t, [f"box {t}"]) for t in boxes), lost))
    assert all(p == f"picture {t}" and b == [f"box {t}"] for t, p, b in pairs)
    return [t for t, *_ in pairs], dict(lost)


def test_pictures_and_boxes_join_by_time_stamp():
    assert joined([0, 33, 66, 100], [0, 33, 66, 100]) == ([0, 33, 66, 100], {})


def test_a_picture_without_boxes_is_dropped_and_counted():
    assert joined([0, 33, 66, 100], [0, 66, 100]) == ([0, 66, 100], {"pictures without boxes": 1})
    assert joined([0, 33, 66], [0]) == ([0], {"pictures without boxes": 2})
    assert joined([0, 33], []) == ([], {"pictures without boxes": 2})


def test_boxes_without_a_picture_never_go_to_another_one():
    assert joined([33, 100], [0, 33, 66, 100]) == ([33, 100], {"boxes without a picture": 2})
    assert joined([33, 66], [0, 34, 66]) == ([66], {"boxes without a picture": 2, "pictures without boxes": 1})


def test_an_empty_answer_is_an_answer():
    assert list(board.join(iter([(0, "p")]), iter([(0, [])]), Counter())) == [(0, "p", [])]


class Played:
    """A stream of (second, picture, boxes), as board.Stream reads one."""
    error = None

    def __init__(self, shots):
        self.shots, self.released = iter(shots), False

    def read(self):
        self.taken, picture, self.boxes = next(self.shots, (None, None, None))
        return picture is not None, picture

    def release(self):
        self.released = True


@pytest.fixture
def replay(tmp_path):
    M.write(tmp_path, [None], 4, scale=1 / 6, limit_s=0.5)
    return server.Replay(tmp_path)


def test_a_clip_pairs_frame_n_with_frame_n(replay, monkeypatch):
    top = Played([(n / 30 + 1e-9, f"top {n}", [n]) for n in range(10) if n != 4])        # frame 4 lost its boxes
    side = Played([(n / 30, f"side {n}", None) for n in range(8)])                       # and the side clip is short
    monkeypatch.setattr(board, "Stream", lambda source, detector=None, lost=None: top if "overhead" in source else side)
    frames = list(board.BoardClip(replay, "detector").frames())
    assert [f.n for f in frames] == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    assert [(f.overhead, f.side, f.boxes) for f in frames] == [
        (f"top {n}", f"side {n}" if n < 8 else None, [n]) for n in (0, 1, 2, 3, 5, 6, 7, 8, 9)]
    assert all(f.truth is replay.frame_truth[f.n] and f.t == pytest.approx(f.n / 30) for f in frames)
    assert top.released and side.released


def test_a_clip_that_breaks_off_is_an_error(replay, monkeypatch):
    broken = Played([(0.0, "top 0", [])])
    broken.error = "the decoder stopped"
    monkeypatch.setattr(board, "Stream", lambda source, detector=None, lost=None: broken if "overhead" in source else Played([]))
    with pytest.raises(RuntimeError, match="the decoder stopped"):
        list(board.BoardClip(replay, "detector").frames())


def test_live_takes_the_side_picture_nearest_in_time_not_in_arrival(tmp_path):
    """The overhead picture arrives after its boxes, so the clock of its arrival would pick a later side picture."""
    import time
    sizes = {"overhead": (192, 108), "side": (128, 72)}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({k: {"size": sizes[k], "homography": M.homography(cam).tolist()}
                                for k, cam in (("overhead", M.OVERHEAD), ("side", M.SIDE))}))
    start = time.monotonic()

    class Late:
        """Picture n is taken at n / 30 s and arrives `delay` later."""
        def __init__(self, size, delay):
            self.size, self.delay, self.n = size, delay, 0

        def read(self):
            self.n += 1
            self.taken, self.boxes = start + self.n / 30, [["AS", 90.0, 0, 0, self.n / 1000, 0]]
            time.sleep(max(0, self.taken + self.delay - time.monotonic()))
            return True, np.full((*self.size[::-1], 3), self.n, np.uint8)

        def release(self):
            pass
    source = board.BoardCameras((0, 1), path, "detector")
    source.cameras["overhead"].opener = lambda name, size: Late(size, 0.08)
    source.cameras["side"].opener = lambda name, size: Late(size, 0.0)
    got = []
    for frame in source.frames():
        got.append(frame)
        if len(got) == 20:
            break
    got = [f for f in got if f and f.side is not None]
    assert len(got) >= 15
    assert all(f.overhead[0, 0, 0] == f.side[0, 0, 0] == round(1000 * f.boxes[0][4]) for f in got)


# ---- the detector's boxes

@pytest.fixture
def detector(tmp_path):
    model = tmp_path / "table.tflite"
    model.write_bytes(b"x")
    return board.Detector(model, results=board.IMSDK_MOST)


def test_every_label_the_board_writes_can_be_a_structure_name(detector):
    """IMSDK drops a box whose label starts with a digit, so 10H can't be sent under its own name."""
    path = detector.chain.split("labels=")[1].split()[0]
    numbered = json.loads(Path(path).read_text())
    names = [c["label"] for c in json.loads(board.LABELS.read_text())]
    assert [detector.names[e["label"]] for e in numbered] == names and len(names) == 56
    assert all(e["label"][0].isalpha() and e["label"].isalnum() for e in numbered)
    assert [e["id"] for e in numbered] == list(range(56))


def test_boxes_come_back_in_overhead_pixels(detector):
    """qtimlpostprocess counts from 0 to 1 over the picture's 1080 lines, not the input's 1088
    (measured on the board: results/board/coordinates.log)."""
    tens = next(k for k, name in detector.names.items() if name == "10H")
    x, y, w, h = 1412.1, 871.47, 169.45, 169.45
    text = meta.serialize(meta.Frame(0, [meta.Box(tens, 87.5, x / 1920, y / 1080, w / 1920, h / 1080)]))
    frame = observe.Frame(0, 0.0, np.zeros((1080, 1920, 3), np.uint8), boxes=detector.boxes(text))
    box, = board.BoardModels.detect(None, frame)
    assert (box.name, box.score) == ("10H", pytest.approx(0.875))
    assert (box.x, box.y, box.w, box.h) == pytest.approx((x, y, w, h), abs=0.01)


# ---- the stack reader

def crops_of(folder, every):
    """The app's own crops of a rendered round: (crops, chips)."""
    source, crops = server.Replay(folder), []
    for frame in source.frames():
        if frame.n % every == 0:
            crops += [observe.stack_crop(frame.side, source.views["side"], s["x"], s["y"]) for s in frame.truth["stacks"]]
    return [c for c in crops if c is not None]


def same_answers(ckpt, onnx, crops):
    torch = pytest.importorskip("torch")
    import stack_net
    stack_net.export(argparse.Namespace(ckpt=ckpt, out=str(onnx)))
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    reader = stack_net.StackNet()
    reader.load_state_dict(saved["model"])
    logits = stack_net.predict(reader, torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2), "cpu")
    ours = board.BoardModels(onnx)
    x = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32) / 255
    ours.reader.setInput(x)
    answers = ours.reader.forward()
    assert round(float(answers[0, -1]), 4) == saved["level"]
    worst = np.abs(answers[:, :-1].reshape(-1, 5, 4) - logits.numpy()).max()
    (labels, conf), (their_labels, their_conf) = board.decide(answers[:, :-1].reshape(-1, 5, 4)), stack_net.decide(logits)
    print(f"{len(crops)} crops: logits differ by {worst:.2g} at most, confidence by {np.abs(conf - their_conf.numpy()).max():.2g}")
    assert worst < 1e-3 and (labels == their_labels.numpy()).all()
    theirs = observe.chips_from_logits(stack_net.decide, logits, saved["level"])
    batches = [ours.read_stacks(None, None, crops[i:i + 5]) for i in range(0, len(crops), 5)]      # as the app asks: a few at a time
    assert sum(batches, []) == theirs
    assert ours.read_stacks(None, None, [None, crops[0], None]) == [None, theirs[0], None]
    return theirs


def test_the_onnx_reader_answers_like_pytorch(tmp_path):
    torch = pytest.importorskip("torch")
    import stack_net
    torch.manual_seed(1)
    torch.save({"model": stack_net.StackNet().state_dict(), "level": 0.265}, tmp_path / "last.pth")
    crops = list(np.random.default_rng(0).integers(0, 256, (12, 96, 96, 3), np.uint8))
    same_answers(tmp_path / "last.pth", tmp_path / "stack.onnx", crops)


@pytest.mark.skipif(not (SPARE / "runs/stack_preview/last.pth").is_file(), reason="the trained preview reader is not here")
def test_a_trained_reader_answers_the_same_on_rendered_crops(tmp_path):
    crops = crops_of(SPARE / "film/late_chip_added_0034", 4)
    reads = same_answers(SPARE / "runs/stack_preview/last.pth", tmp_path / "stack.onnx", crops)
    print(f"{sum(r is not None for r in reads)} of {len(reads)} read, the rest not sure")
    assert len(crops) > 100 and any(reads)


def test_decide_matches_on_awkward_logits():
    torch = pytest.importorskip("torch")
    import stack_net
    logits = np.random.default_rng(0).normal(0, 4, (5000, 5, 4)).astype(np.float32)
    labels, conf = board.decide(logits)
    their_labels, their_conf = stack_net.decide(torch.from_numpy(logits))
    assert (labels == their_labels.numpy()).all() and (conf == 0).any() and (conf > 0).any()
    assert np.allclose(conf, their_conf.numpy(), atol=1e-6)


def test_the_board_never_needs_pytorch():
    """The container has none. A fresh Python, as torch may be loaded in this one."""
    code = ("import sys; sys.modules['torch'] = None; sys.path[:0] = ['scripts/app', 'scripts/board']; "
            "import server, imsdk_source; print('fine')")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout == "fine\n"


# ---- more boxes than qtimlpostprocess can return

def output(n, rng):
    """A made-up network output: n objects with three boxes each and a lot of unsure ones, as floats [6, m]."""
    from eval_detector import decode
    spots = np.stack(np.meshgrid(np.arange(20), np.arange(10)), -1).reshape(-1, 2)[rng.permutation(200)[:n]] * (95, 105) + 10.0
    rows = []
    for x, y in spots:
        cls = int(rng.integers(0, 56))
        for k in range(3):
            jump = rng.normal(0, 1.5, 4)
            rows.append([x + jump[0], y + jump[1], x + 40 + jump[2], y + 60 + jump[3], rng.uniform(0.45, 1), cls if k else rng.integers(0, 56)])
    for _ in range(3000):
        x, y = rng.uniform(0, 1800), rng.uniform(0, 1000)
        rows.append([x, y, x + 30, y + 40, rng.uniform(0, 0.39), rng.integers(0, 56)])
    rows = np.array(rows, np.float32)[rng.permutation(len(rows))]
    yolox = np.zeros((len(rows), 61), np.float32)               # the same boxes as YOLOX gives them: center, size, object, classes
    yolox[:, :2], yolox[:, 2:4], yolox[:, 4] = (rows[:, :2] + rows[:, 2:4]) / 2, rows[:, 2:4] - rows[:, :2], 1
    yolox[np.arange(len(rows)), 5 + rows[:, 5].astype(int)] = rows[:, 4]
    raw = np.concatenate([rows[:, :4].ravel(), rows[:, 4], rows[:, 5]])
    return raw.astype(np.float32), decode(yolox, 0.4)


@pytest.mark.parametrize("n", [0, 3, 110, 140])
def test_own_reader_answers_like_the_scoring_code(tmp_path, n):
    model = tmp_path / "net.tflite"
    model.write_bytes(b"x")
    detector = board.Detector(model, results=300)
    assert "qtimlpostprocess" not in detector.chain and "type=FLOAT32" in detector.chain
    raw, (box, score, cls) = output(n, np.random.default_rng(n))
    found = detector.boxes(raw.tobytes())
    names = list(detector.names.values())
    assert len(found) == len(box) >= n
    want = sorted((names[c], round(100 * float(s), 2), *np.round(b)) for b, s, c in zip(box, score, cls))
    got = sorted((name, round(p, 2), *np.round([x * 1920, y * 1080, (x + w) * 1920, (y + h) * 1080])) for name, p, x, y, w, h in found)
    assert [g[:2] for g in got] == [q[:2] for q in want]
    assert np.abs(np.array([g[2:] for g in got]).reshape(-1, 4) - np.array([q[2:] for q in want]).reshape(-1, 4)).max(initial=0) <= 1


def test_too_many_boxes_are_said_not_hidden(tmp_path, capsys):
    model = tmp_path / "net.tflite"
    model.write_bytes(b"x")
    raw, _ = output(60, np.random.default_rng(1))
    found = board.Detector(model, results=51).boxes(raw.tobytes())
    assert len(found) == 51 and [q[1] for q in found] == sorted((q[1] for q in found), reverse=True)
    assert "only the surest 51" in capsys.readouterr().err


def test_imsdk_is_never_asked_for_more_than_it_gives(tmp_path):
    """Its `results` goes from 0 to 50 (mlpostprocess.c); 150 was ignored without an error and 5 boxes a frame came back."""
    model = tmp_path / "net.tflite"
    model.write_bytes(b"x")
    assert "results=50 " in board.Detector(model, results=50).chain
    assert "results=" not in board.Detector(model, results=51).chain


def test_both_readers_put_a_box_in_the_same_place():
    """The 10 of spades of gate2_b.mp4, frame 0, as the network gave it on the board and as qtimlpostprocess reported it."""
    raw = np.array([590.5, 366.25, 614.5, 401.75, 0.8906, 50], np.float32).reshape(6, 1)
    (cls, score, *place), = board.read_output(raw, 0.4)
    assert (cls, score) == (50, pytest.approx(0.8906)) and place == pytest.approx([0.30755, 0.33912, 0.0125, 0.03287], abs=1e-5)
