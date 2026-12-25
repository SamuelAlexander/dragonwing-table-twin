"""Check imsdk_source.py on the board, inside the container. Every line it prints is one JSON result.

    cd /home/qimsdk/table-twin
    python3 scripts/board/check_source.py coordinates --clip DIR --board table.tflite
    python3 scripts/board/decode_video.py --input DIR/overhead.mp4 --model table.tflite --confidence 1 \
        --labels models/table_labels.json --out alone.jsonl
    python3 scripts/board/check_source.py frames --clip DIR --board table.tflite --boxes alone.jsonl
    python3 scripts/board/check_source.py chain --clip DIR --board table.tflite --stacks stack.onnx
    python3 scripts/board/check_source.py speed --clip DIR --board table.tflite --stacks stack.onnx

coordinates  the detector's raw boxes, in pixels of its 1920 x 1088 input, against what qtimlpostprocess makes of them
frames       every frame of a clip once, with the pictures OpenCV reads from the same clip and the boxes that
             decode_video.py, a pipeline without any joining, finds in the frame of that number
chain        the whole app with the truth's boxes in place of the detector's, which still runs: what is raised?
speed        the app as it is, with the detector's own boxes, as fast as it goes, and the milliseconds of every stage.
             Pin every core's governor to performance first, or the result is marked "smoke"
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/app"), str(ROOT / "scripts/board")]
import imsdk_source as board  # noqa: E402
import server  # noqa: E402
from observe import Box  # noqa: E402

LOW = 0.01                          # an untrained detector is never sure: this keeps some of its boxes


def say(**result):
    print(json.dumps(result), flush=True)


class KnownBoxes(board.BoardModels):
    """The truth's boxes. The stacks are read for real."""
    label = "Test input: known boxes"

    def detect(self, frame):
        super().detect(frame)
        return [Box(name, 0.99, *xywh) for name, *xywh in frame.truth["boxes"]]


def coordinates(a):
    """One pipeline with taps on the input tensor and on the raw output."""
    detector = board.Detector(a.board, perf=a.perf, conf=LOW, results=board.IMSDK_MOST)
    tap = "tee name={0} {0}. ! queue ! appsink name=raw_{0} sync=false async=false max-buffers=2 {0}. ! queue"
    chain = detector.chain.replace("! qtimltflite", f"! {tap.format('input')} ! qtimltflite", 1)
    detector.chain = chain.replace("! qtimlpostprocess", f"! {tap.format('output')} ! qtimlpostprocess", 1)
    stream = board.Stream(board.clip(a.clip / "overhead.mp4"), detector)
    raw_of = {k: stream.pull(f"raw_{k}", lambda b, _: b.extract_dup(0, b.get_size())) for k in ("input", "output")}
    off = {1080: [], 1088: []}
    placed, order, labels, frames = [], [], 0, 0
    for _ in range(60):
        ok, picture = stream.read()
        tensor = np.frombuffer(next(raw_of["input"])[1], np.uint8).reshape(1088, 1920, 3)
        raw = np.frombuffer(next(raw_of["output"])[1], np.float32).reshape(6, -1)
        n = raw.shape[1]
        boxes, classes = raw[:4].reshape(n, 4), raw[5]
        placed.append(int(np.abs(tensor[:1080].astype(int) - picture[..., ::-1]).max()))
        order.append(int(tensor[1080:].max()))
        frames += ok
        for name, _, x, y, w, h in stream.boxes:
            for lines, errors in off.items():
                corners = np.array([x * 1920, y * lines, (x + w) * 1920, (y + h) * lines])
                far = np.abs(boxes - corners).max(1)
                errors.append(float(far.min()))
                if lines == 1080:
                    same = classes[far < 0.01].astype(int)
                    labels += name in {detector.names[f"n{c}"] for c in same}
    stream.release()
    say(check="coordinates", frames=frames, boxes=len(off[1080]), input_minus_picture_max=max(placed),
        padding_lines_max=max(order), px_off_if_1080_lines=round(max(off[1080]), 4),
        px_off_if_1088_lines=[round(f(off[1088]), 3) for f in (min, max)], labels_that_match=labels)


def frames(a):
    alone = [json.loads(line)["boxes"] for line in a.boxes.open()]
    source = board.BoardClip(server.Replay(a.clip), board.Detector(a.board, perf=a.perf, conf=LOW, results=a.results))
    clips = {name: cv2.VideoCapture(str(a.clip / f"{name}.mp4")) for name in ("overhead", "side")}
    numbers, off, same, distinct = [], {name: [] for name in clips}, 0, set()
    for frame in source.frames():
        numbers.append(frame.n)
        for name, reader in clips.items():
            off[name].append(float(np.abs(getattr(frame, name).astype(int) - reader.read()[1]).mean()))
        found = [[name, round(score, 2), *(round(v, 5) for v in place)] for name, score, *place in frame.boxes]
        same += found == alone[frame.n]
        distinct.add(json.dumps(found))
    say(check="frames", clip=a.clip.name, in_truth=len(source.replay.frame_truth), given=len(numbers),
        every_one_once_in_order=numbers == list(range(len(source.replay.frame_truth))), lost=dict(source.lost),
        picture_minus_opencv_mean_worst={k: round(max(v), 2) for k, v in off.items()},
        boxes_as_alone=same, different_box_sets=len(distinct))


def timed(owner, name, spent):
    """Adds up the seconds that owner.name takes."""
    inner = getattr(owner, name)

    def outer(*args):
        began = time.perf_counter()
        result = inner(*args)
        spent[name] = spent.get(name, 0.0) + time.perf_counter() - began
        return result
    setattr(owner, name, outer)


def run(a, models=KnownBoxes):
    """The clip once through the engine, as server.py runs it. Returns the engine, the events and the seconds spent."""
    source = board.BoardClip(server.Replay(a.clip), board.Detector(a.board, perf=a.perf, results=a.results))
    engine = server.Engine(source, models(a.stacks), fast=True, loop=False, find_hands=True)
    spent, events, waited, ends = {}, [], 0.0, []
    timed(engine.models, "read_stacks", spent)
    timed(engine.observer, "hands", spent)
    timed(engine, "publish", spent)
    frames, before = source.frames(), time.perf_counter()
    while (frame := next(frames, None)) is not None:
        waited += time.perf_counter() - before
        events += engine.process(frame, frame.t)
        engine.publish(frame.t)
        before = time.perf_counter()
        ends.append(before)
        if len(ends) == 1:
            waited, spent0, stages0 = 0.0, dict(spent), dict(engine.stage_s)     # the first frame loads the network
    k = 1000 / (len(ends) - 1)
    ms = {"wait for the source": waited * k, **{f"engine: {s}": (v - stages0[s]) * k for s, v in engine.stage_s.items()},
          **{f"in it: {s}": (v - spent0.get(s, 0)) * k for s, v in spent.items()}}
    return engine, events, (len(ends) - 1) / (ends[-1] - ends[0]), {s: round(v, 2) for s, v in ms.items()}


def chain(a):
    engine, events, *_ = run(a)
    planted = engine.source.replay.truth["cheat"]
    say(check="chain", clip=a.clip.name, frames=engine.count, lost=dict(engine.source.lost),
        planted=planted and {k: planted[k] for k in ("expected_alert", "spot", "t_event")},
        raised=[{k: e[k] for k in ("type", "spot", "t_event", "t_raised")} for e in engine.alerts],
        not_sure=sum(e["type"] == "not_sure" for e in events))


def speed(a):
    engine, _, fps, ms = run(a, board.BoardModels)
    governors = {p.read_text().strip() for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")}
    say(check="speed", grade="pinned" if governors == {"performance"} else "smoke", clip=a.clip.name, frames=engine.count, fps=round(fps, 1), ms_per_frame=ms,
        perf=a.perf, most_boxes=a.results, governor=sorted(governors),
        lost=dict(engine.source.lost), raised=[e["type"] for e in engine.alerts])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    checks = {f.__name__: f for f in (coordinates, frames, chain, speed)}
    ap.add_argument("what", choices=checks)
    ap.add_argument("--clip", type=Path, required=True, help="folder with overhead.mp4, side.mp4 and truth.json")
    ap.add_argument("--board", required=True, help="the detector's tflite")
    ap.add_argument("--stacks", help="the stack reader's onnx")
    ap.add_argument("--boxes", type=Path, help="what decode_video.py wrote")
    ap.add_argument("--results", type=int, default=board.MAX_BOXES, help="most boxes a frame; up to 50 qtimlpostprocess reads them")
    ap.add_argument("--perf", default="1", help="htp_performance_mode")
    args = ap.parse_args()
    checks[args.what](args)
