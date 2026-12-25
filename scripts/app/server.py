"""Table Twin on screen: the camera live, the drawn table in its corner, and a rewind on every alert.

    python scripts/app/server.py --replay DIR --boxes boxes.jsonl --stacks stack.onnx     # boxes the board's NPU found earlier
    python scripts/app/server.py --replay DIR --oracle              # known answers, tests the app
    python scripts/app/server.py --replay DIR --models runs         # the trained networks
    python scripts/app/server.py --live --cameras 0 1 --calibration calibration.json --models runs
    on the IQ-9075, in the container: --board table.tflite --stacks stack.onnx in place of --models runs
    then open http://127.0.0.1:8080. Keys: R replays the last alert, L goes back to live, N starts a new
    table (press it with no hand over the felt).

DIR holds overhead.mp4, side.mp4 and truth.json (see Replay). The page gets the camera as MJPEG on
/stream.mjpg and everything else as server-sent events on /events. It listens on this computer only.
"""
import argparse
import json
import signal
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parent
ROOT = APP.parents[1]
sys.path[:0] = [str(APP), str(APP.parent / "table"), str(APP.parent / "board")]
from hands import HandFinder  # noqa: E402
from layout import Layout  # noqa: E402
from live import LiveCameras  # noqa: E402
from ledger import Ledger  # noqa: E402
from observe import STACK_MID_MM, Frame, Observer, OracleModels, TorchModels, View, load_calibration  # noqa: E402
from picture import Painter, before_after, describe, spot_name  # noqa: E402
from rewind import SPEED, Buffer, Director, Shot, make_clip  # noqa: E402

WEB = ROOT / "web"
CLOSE_PX, CLOSE_MM = (640, 384), 100.0                  # a close-up: its size, and how much table it shows
CLOSE_AT = (0.6, 0.55)                                  # where in it the object is, right of the words
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".ttf": "font/ttf"}


# ---- sources: each gives views, fps, label, note, and frames()

class Replay:
    """A recorded round as scripts/tablegen/film.py writes it: overhead.mp4, side.mp4, truth.json.

    Used from truth.json: fps, data ("rendered" or "drawn"), classes, cameras {overhead, side} with
    size and table_mm_to_px, and per frame boxes [class, x, y, w, h, ...] in overhead pixels, stacks
    {x, y, chips bottom to top, visible_side} and hands {x, y, r} in mm, with kind "arm" for a sleeve.
    """
    label = "Recorded clip"

    def __init__(self, folder, calibration=None, boxes=None):
        """boxes: what board/decode_video.py wrote for this clip, a line a frame."""
        self.folder = Path(folder)
        missing = [n for n in ("truth.json", "overhead.mp4", "side.mp4") if not (self.folder / n).is_file()]
        if missing:
            raise SystemExit(f"{self.folder} has no {' and no '.join(missing)}")
        self.truth = json.loads((self.folder / "truth.json").read_text())
        self.fps = float(self.truth.get("fps", 30))
        note = self.truth.get("data", "recorded")
        self.note = note[0].upper() + note[1:]
        self.frame_truth = read_truth(self.truth)
        self.boxes = [json.loads(line)["boxes"] for line in Path(boxes).read_text().splitlines()] if boxes else None
        if boxes and len(self.boxes) != len(self.frame_truth):
            raise SystemExit(f"{boxes} has {len(self.boxes)} frames, the clip {len(self.frame_truth)}")
        self.views = load_calibration(calibration) if calibration else {
            name: View(cam["table_mm_to_px"], cam["size"]) for name, cam in self.truth["cameras"].items()}

    def frames(self):
        top, side = (cv2.VideoCapture(str(self.folder / f"{name}.mp4")) for name in ("overhead", "side"))
        try:
            for n, truth in enumerate(self.frame_truth):
                ok, overhead = top.read()
                if not ok:
                    return
                yield Frame(n, n / self.fps, overhead, side.read()[1] if side.isOpened() else None, truth,
                            self.boxes[n] if self.boxes else None)
        finally:
            top.release()
            side.release()


def read_truth(truth):
    """What the oracle and the hands need of every frame, with class names in place of numbers."""
    names = truth["classes"]
    return [{"boxes": [[names[c], x, y, w, h] for c, x, y, w, h, *_ in f["boxes"]], "stacks": f["stacks"],
             "hands": [{k: h[k] for k in ("kind", "x", "y", "r") if k in h} for h in f["hands"]]} for f in truth["frames"]]


# ---- the engine

class Engine:
    """Reads the source, keeps the ledger, the buffer and the director, and publishes the screen."""

    def __init__(self, source, models, fast=False, loop=True, quality=80, find_hands=False):
        self.source, self.models, self.fast, self.loop, self.quality = source, models, fast, loop, quality
        self.overhead = source.views["overhead"]
        self.find_hands = find_hands
        self.live = getattr(source, "live", False)
        known = None if find_hands else "Test input: hands are known answers"
        self.notes = [n for n in (models.label or known, source.note) if n]
        self.buffer, self.director = Buffer(), Director()
        self.changed = threading.Condition()
        self.actions = deque()
        self.seq, self.jpeg, self.state = 0, b"", "{}"
        self.times = deque(maxlen=120)
        self.stage_s = {"look": 0.0, "ledger": 0.0, "jpeg": 0.0}
        self.count = 0
        self.alerts = []
        self.stopping = False
        self.sit_down(0.0)

    def sit_down(self, t0):
        """A new table: at the start, and whenever a replay starts over."""
        self.t0 = t0
        self.observer = Observer(self.overhead, self.source.views.get("side"), self.models,
                                 HandFinder(self.overhead).look if self.find_hands else lambda f: f.truth["hands"])
        self.ledger = Ledger(Layout())
        self.painter = Painter(self.ledger)

    # -- one frame

    def process(self, frame, now):
        clock = time.perf_counter()
        frame.t += self.t0
        obs = self.observer.observe(frame)
        clock = self.spent("look", clock)
        events = self.ledger.step(obs)
        picture = self.painter.picture(obs, events)
        clock = self.spent("ledger", clock)
        _, jpeg = cv2.imencode(".jpg", frame.overhead, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        side = None
        if frame.side is not None:
            side = cv2.imencode(".jpg", frame.side, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes()
        self.spent("jpeg", clock)
        shot = Shot(frame.t, jpeg.tobytes(), picture, side, obs["hands"])
        self.buffer.add(shot)
        self.director.add(shot)
        for event in events:
            if event["type"] != "not_sure":
                event = self.painter.with_place(event)
                clip = make_clip(self.buffer, event, describe(event, self.ledger.cutoff), self.ledger.cutoff, picture)
                clip.close = self.close_ups(event)
                self.alerts.append(event)
                self.director.alert(clip, now)
        self.count += 1
        self.times.append(time.perf_counter())
        return events

    def spent(self, stage, since):
        now = time.perf_counter()
        self.stage_s[stage] += now - since
        return now

    # -- the screen

    def screen(self, now):
        """(jpeg, state) for this moment."""
        while self.actions:
            action = self.actions.popleft()
            if action == "table":
                self.sit_down(self.t0)
            else:
                getattr(self.director, {"replay": "replay", "live": "back_to_live"}[action])(now)
        shot, mode, clip = self.director.tick(now)
        problem = getattr(self.source, "problem", None)
        state = {"mode": mode, "label": self.source.label, "notes": self.notes + [problem] * bool(problem), "size": self.overhead.size,
                 "picture": shot.picture, "can_replay": self.director.last is not None, "alert": None}
        if clip:
            place = clip.event["place"]
            line = clip.timeline
            state["alert"] = {**clip.words, "spot": spot_name(clip.event["spot"]), "place": place,
                              "box": self.camera_box(place), "timeline": line, "t": shot.t, "speed": SPEED,
                              "close": [words for words, _ in clip.close], "id": round(clip.event["t_raised"] * 1000)}
        return shot.jpeg, state

    def close_ups(self, event):
        """The object before and after, cut from the camera that shows it best: [(words, JPEG), ...]."""
        place, out = event["place"], []
        card = place["kind"] == "card"
        view = self.overhead if card else self.source.views.get("side")
        for words, t in zip(before_after(event), (event["t_before"], event["t_raised"])):
            shot = self.buffer.clear(t, place["x"], place["y"], 60, 3.0)
            jpeg = shot and (shot.jpeg if card else shot.side)
            if not (view and jpeg):
                return []
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            u, v, ppm = (*view.px(place["x"], place["y"]), 1.0) if card else view.project(place["x"], place["y"], STACK_MID_MM)
            if card:
                ppm = float(np.hypot(*np.subtract(view.px(place["x"] + 1, place["y"]), (u, v))))
            k = CLOSE_PX[0] / (CLOSE_MM * ppm)
            at = [share * size for share, size in zip(CLOSE_AT, CLOSE_PX)]
            cut = cv2.warpAffine(image, np.array([[k, 0, at[0] - k * u], [0, k, at[1] - k * v]]), CLOSE_PX,
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            out.append((words, cv2.imencode(".jpg", cut, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()))
        return out

    def camera_box(self, place):
        """The mark's rectangle in camera pixels: x, y, w, h."""
        x, y, w, h = (place[k] for k in "xywh")
        corners = np.array([self.overhead.px(x + i * w / 2, y + j * h / 2) for i in (-1, 1) for j in (-1, 1)])
        (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
        return [round(float(v), 1) for v in (x0, y0, x1 - x0, y1 - y0)]

    def publish(self, now):
        jpeg, state = self.screen(now)
        text = json.dumps(state)
        with self.changed:
            self.jpeg, self.state = jpeg, text
            self.seq += 1
            self.changed.notify_all()

    # -- the loop

    def run(self):
        while not self.stopping:
            began, t_last = time.monotonic(), 0.0
            for frame in self.source.frames():
                if self.stopping:
                    return
                if frame is None:                           # no new picture: the screen says why
                    if self.director.live:
                        self.publish(time.monotonic())
                    continue
                t_last = frame.t
                if not self.fast and not self.live:
                    late = time.monotonic() - began - frame.t
                    if late < 0:
                        time.sleep(-late)
                    else:
                        began += max(0.0, late - 0.1)       # too slow for the clip: play it slower, skip nothing
                self.process(frame, time.monotonic())
                self.publish(time.monotonic())
            if self.loop:
                self.sit_down(self.t0 + t_last + 1 / self.source.fps)
                continue
            while not self.stopping:                        # the clip is over; the rewind still works
                self.publish(time.monotonic())
                time.sleep(1 / self.source.fps)

    def stats(self):
        span = self.times[-1] - self.times[0] if len(self.times) > 1 else 0
        return {"frames": self.count, "fps_now": round((len(self.times) - 1) / span, 1) if span else None,
                "ms_per_frame": {k: round(1000 * v / max(self.count, 1), 2) for k, v in self.stage_s.items()},
                "alerts": len(self.alerts), "buffer_frames": len(self.buffer.shots),
                "buffer_mb": round(sum(len(s.jpeg) for s in list(self.buffer.shots)) / 1e6, 1),
                "input": self.notes, "as_fast_as_possible": self.fast, "lost": dict(getattr(self.source, "lost", {}))}


# ---- the web side

def handler_for(engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 10

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/stream.mjpg":
                    self.stream()
                elif path == "/events":
                    self.events()
                elif path in ("/before.jpg", "/after.jpg"):
                    clip = engine.director.clip or engine.director.last
                    close = clip and clip.close
                    if close:
                        self.reply(close[path == "/after.jpg"][1], "image/jpeg")
                    else:
                        self.reply(b"not found", "text/plain", 404)
                elif path == "/stats":
                    self.reply(json.dumps(engine.stats()).encode(), "application/json")
                else:
                    self.file("/index.html" if path == "/" else path)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True

        def do_POST(self):
            action = {"/replay": "replay", "/live": "live", "/table": "table"}.get(self.path)
            if action:
                engine.actions.append(action)
            self.reply(b"", "text/plain", 204 if action else 404)

        def file(self, path):
            found = (WEB / path.lstrip("/")).resolve()
            if not found.is_relative_to(WEB) or not found.is_file() or found.suffix not in TYPES:
                return self.reply(b"not found", "text/plain", 404)
            self.reply(found.read_bytes(), TYPES[found.suffix])

        def reply(self, body, kind, code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def start(self, kind):
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def updates(self, what):
            """Every new value of engine.<what>; the same value again after 0.2 s."""
            seq, last, sent = -1, None, 0.0
            while not engine.stopping:
                with engine.changed:
                    engine.changed.wait_for(lambda: engine.seq != seq or engine.stopping, 1.0)
                    seq, value = engine.seq, getattr(engine, what)
                now = time.monotonic()
                if value and (value is not last and value != last or now - sent > 0.2):
                    last, sent = value, now
                    yield value

        def stream(self):
            self.start("multipart/x-mixed-replace; boundary=frame")
            self.wfile.write(b"--frame\r\n")
            for jpeg in self.updates("jpeg"):
                # The next boundary goes out at once: Chrome shows a part only when it has seen its end.
                self.wfile.write(b"Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                                 + jpeg + b"\r\n--frame\r\n")

        def events(self):
            self.start("text/event-stream")
            for state in self.updates("state"):
                self.wfile.write(b"data: " + state.encode() + b"\n\n")

        def log_message(self, *_):
            pass
    return Handler


def serve(engine, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), handler_for(engine))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", metavar="DIR", help="overhead.mp4, side.mp4 and truth.json")
    source.add_argument("--live", action="store_true", help="the two cameras, see live.py")
    ap.add_argument("--cameras", nargs=2, metavar=("OVERHEAD", "SIDE"), help="with --live: numbers, /dev/video paths or files")
    brain = ap.add_mutually_exclusive_group()
    brain.add_argument("--oracle", action="store_true", help="known answers in place of the models")
    brain.add_argument("--models", metavar="DIR", help="folder with s/last.pth and stack/last.pth")
    brain.add_argument("--board", metavar="TFLITE", help="on the IQ-9075: this detector on the NPU, see board/imsdk_source.py")
    brain.add_argument("--boxes", metavar="JSONL", help="the boxes board/decode_video.py saved for this --replay: runs on any computer")
    ap.add_argument("--stacks", metavar="ONNX", help="with --board or --boxes: the stack reader, from stack_net.py onnx")
    ap.add_argument("--perf", default="1", help="with --board: the NPU's htp_performance_mode")
    ap.add_argument("--hands", choices=["truth", "found"], help="found: by the hand finder (always so with --live and --board)")
    ap.add_argument("--yolox", default=str(ROOT / "vendor/YOLOX"), help="YOLOX source, for --models")
    ap.add_argument("--calibration", help="calibration.json, in place of the clip's own homographies")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--once", action="store_true", help="stop at the end of the clip, don't start over")
    ap.add_argument("--fast", action="store_true", help="as fast as this computer can, to measure it")
    a = ap.parse_args()
    if a.live and not (a.cameras and a.calibration and (a.models or a.board) and a.hands != "truth"):
        ap.error("--live needs --cameras, --calibration and --models or --board; its hands are always found")
    if not (a.oracle or a.models or a.board or a.boxes):
        ap.error("choose --boxes JSONL, --oracle, --models DIR or --board TFLITE")
    if (a.board or a.boxes) and not (a.stacks and a.hands != "truth"):
        ap.error("--board and --boxes need --stacks; their hands are always found")
    if a.boxes and a.live:
        ap.error("--boxes goes with --replay")
    if a.board:
        from imsdk_source import BoardCameras, BoardClip, BoardModels, Detector
        detector, models = Detector(a.board, perf=a.perf), BoardModels(a.stacks)
        source = (BoardCameras(a.cameras, a.calibration, detector) if a.live
                  else BoardClip(Replay(a.replay, a.calibration), detector))
    elif a.boxes:
        from imsdk_source import BoardModels
        source, models = Replay(a.replay, a.calibration, a.boxes), BoardModels(a.stacks)
    else:
        source = LiveCameras(a.cameras, a.calibration) if a.live else Replay(a.replay, a.calibration)
        models = OracleModels() if a.oracle else TorchModels(a.models, a.yolox)
    engine = Engine(source, models, fast=a.fast, loop=not a.once, find_hands=bool(a.live or a.board or a.boxes or a.hands == "found"))
    signal.signal(signal.SIGTERM, signal.default_int_handler)       # `kill` closes the cameras and the NPU too
    serve(engine, a.port)
    print(f"http://127.0.0.1:{a.port}  ({engine.source.label}. {'. '.join(engine.notes)})", flush=True)
    try:
        engine.run()
    except KeyboardInterrupt:
        engine.stopping = True


if __name__ == "__main__":
    main()
