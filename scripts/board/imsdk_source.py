"""The table through IMSDK on the IQ-9075: the app's cameras or clip, with the detector on the NPU.

    camera or mp4 -> tee -> qtimlvconverter -> qtimltflite (NPU) -> read_output (or qtimlpostprocess, up to 50) -> boxes
                         -> qtivtransform -> picture

The side camera has only the picture branch. Pictures and boxes are joined by time stamp, never by order of
arrival. Runs inside the container of start_container.sh, through scripts/app/server.py --board. GStreamer is
only loaded when a stream opens, so the rest can be tested on any computer.
"""
import json
import os
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "app")]
import imsdk_meta as meta  # noqa: E402
from live import LiveCameras  # noqa: E402
from observe import Frame, boxes_from_board, chips_from_logits  # noqa: E402

LABELS = HERE.parents[1] / "models/table_labels.json"
LOADING = threading.Lock()
MAX_BOXES = 150                     # most boxes a frame. The fullest table shows 110: 26 cards with four corners each and 6 stacks
                                    # (scripts/tablegen/full_table.py)
IMSDK_MOST = 50                     # qtimlpostprocess takes no more; a higher `results` is ignored and its default of 5 stays
PICTURE = (1920, 1080)              # what the network's 1920 x 1088 input holds of the camera, from the top left
WAIT_S = 10.0                       # a stream that is silent for this long has stopped


# ---- the detector

class Detector:
    """The network's part of the pipeline, and the reader of what comes out of it.

    IMSDK drops every box whose label starts with a digit, like 10H, because a GstStructure can't have such a
    name. So the board gets the labels n0, n1, ... and `boxes` puts the real names back.

    Up to 50 boxes qtimlpostprocess reads the network's output. It can't return more, so above that `read_output` does.
    """

    def __init__(self, model, labels=LABELS, perf="1", core=0, conf=0.4, results=MAX_BOXES):
        entries = json.loads(Path(labels).read_text())
        self.names = {f"n{e['id']}": e["label"] for e in entries}
        numbered = Path(tempfile.gettempdir()) / f"{Path(labels).stem}_numbered.json"
        numbered.write_text(json.dumps([{**e, "label": f"n{e['id']}"} for e in entries]))
        settings = json.dumps({"confidence": 100 * conf}).replace('"', '\\"')
        self.conf, self.results = conf, results
        self.chain = ("qtimlvconverter mode=image-batch-non-cumulative image-disposition=top-left ! queue max-size-buffers=2 "
                      f"! qtimltflite name=net model={model} {delegate(model, core, perf)} ! queue max-size-buffers=2 ")
        if results <= IMSDK_MOST:
            self.chain += f'! qtimlpostprocess module=yolov8 results={results} labels={numbered} settings="{settings}" ! text/x-raw'
        else:
            self.chain += "! neural-network/tensors,type=FLOAT32"

    def boxes(self, text):
        """[[label, percent, x, y, w, h], ...] from one buffer. 0 to 1 is the picture, without the input's padding."""
        if self.results <= IMSDK_MOST:
            return [[self.names[b.label], b.confidence, b.x, b.y, b.w, b.h] for b in meta.parse(text).boxes]
        found = read_output(np.frombuffer(text, np.float32).reshape(6, -1), self.conf)
        if len(found) > self.results:
            print(f"IMSDK: {len(found)} boxes in a frame, only the surest {self.results} are kept", file=sys.stderr, flush=True)
        return [[self.names[f"n{c}"], 100 * score, *place] for c, score, *place in found[:self.results]]


def read_output(raw, conf, overlap=0.5):
    """The network's output [6, n] (4 rows of corners in input pixels, box after box, then score and class) as
    [class, score, x, y, w, h], 0 to 1 over the picture, surest first. Of two boxes that overlap by more than half the surer one stays, corners apart from backs and chips."""
    sure = np.flatnonzero(raw[4] >= conf)
    sure = sure[np.argsort(-raw[4][sure], kind="stable")]
    box, score, cls = raw[:4].reshape(-1, 4)[sure], raw[4][sure], raw[5][sure].astype(int)
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    left, found = np.ones(len(sure), bool), []
    for i in range(len(sure)):
        if not left[i]:
            continue
        w = np.minimum(box[i, 2], box[:, 2]) - np.maximum(box[i, 0], box[:, 0])
        h = np.minimum(box[i, 3], box[:, 3]) - np.maximum(box[i, 1], box[:, 1])
        both = np.clip(w, 0, None) * np.clip(h, 0, None)
        left &= (both <= overlap * (area[i] + area - both)) | ((cls < 52) != (cls[i] < 52))
        x0, y0, x1, y1 = (float(v) for v in box[i])
        found.append([int(cls[i]), float(score[i]), x0 / PICTURE[0], y0 / PICTURE[1], (x1 - x0) / PICTURE[0], (y1 - y0) / PICTURE[1]])
    return found


def delegate(model, core, perf):
    """QNN delegate options as qtimltflite wants them. The prepared graph is cached on disk."""
    st = os.stat(model)
    cache = Path(tempfile.gettempdir()) / "qnn_cache"
    cache.mkdir(exist_ok=True)                      # the delegate ignores a folder that doesn't exist
    token = f"{Path(model).stem}-{st.st_size}-{int(st.st_mtime)}-c{core}"
    return ("delegate=external external-delegate-path=libQnnTFLiteDelegate.so external-delegate-options="
            f'"QNNExternalDelegate,backend_type=htp,htp_device_id=(string){core},htp_performance_mode=(string){perf},'
            f'cache_dir={cache},model_token={token};"')


# ---- one stream

def gstreamer():
    """Loaded by one thread at a time: two cameras that open together would find half a list of elements."""
    with LOADING:
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
        Gst.init(None)
        return Gst, GstVideo


def camera(name, size, fps=30):
    """A USB webcam. Its MJPG is decoded on the CPU and copied to hardware buffers, the only ones the NPU path takes."""
    device = f"/dev/video{name}" if str(name).isdigit() else name
    return (f"v4l2src device={device} ! image/jpeg,width={size[0]},height={size[1]},framerate={fps}/1 "
            "! queue leaky=downstream max-size-buffers=1 ! jpegdec ! videoconvert ! video/x-raw,format=NV12 ! qtivtransform "
            "! video/x-raw,format=NV12")


def clip(path):
    return (f"filesrc location={path} ! qtdemux ! h264parse ! v4l2h264dec capture-io-mode=4 output-io-mode=4 "
            "! video/x-raw,format=NV12")


def join(pictures, boxes, lost):
    """(stamp, picture, boxes) for every picture that has boxes of the same stamp. Both come in order of time.
    What has no partner is left out and counted in `lost`."""
    found = next(boxes, None)
    for stamp, picture in pictures:
        while found and found[0] < stamp:
            lost["boxes without a picture"] += 1
            found = next(boxes, None)
        if found and found[0] == stamp:
            yield stamp, picture, found[1]
            found = next(boxes, None)
        else:
            lost["pictures without boxes"] += 1


class Stream:
    """A camera or clip, read like a cv2.VideoCapture. After a read, `taken` is the second the picture was taken
    and `boxes` what the detector found in it."""

    def __init__(self, source, detector=None, live=False, lost=None):
        self.Gst, self.GstVideo = Gst, GstVideo = gstreamer()
        self.detector, self.live = detector, live
        self.taken = self.boxes = self.error = None
        # A camera never waits for a slow reader, a clip always does.
        queue = "queue max-size-buffers=2" + " leaky=downstream" * live
        sink = "appsink sync=false async=false max-buffers=2" + " drop=true" * live
        text = f"{source} ! tee name=t t. ! {queue} ! qtivtransform ! video/x-raw,format=BGR ! {sink} name=picture"
        if detector:
            text += f" t. ! {queue} ! {detector.chain} ! {sink} name=boxes"
        self.pipeline = Gst.parse_launch(text)
        self.pipeline.set_state(Gst.State.PLAYING)
        pictures = self.pull("picture", self.picture)
        self.moments = (join(pictures, self.pull("boxes", self.found), Counter() if lost is None else lost) if detector
                        else ((stamp, picture, None) for stamp, picture in pictures))

    def pull(self, name, convert):
        sink = self.pipeline.get_by_name(name)
        while sample := sink.emit("try-pull-sample", int(WAIT_S * self.Gst.SECOND)):
            buffer = sample.get_buffer()
            yield sample.get_segment().to_running_time(self.Gst.Format.TIME, buffer.pts), convert(buffer, sample)
        failed = self.pipeline.get_bus().pop_filtered(self.Gst.MessageType.ERROR)
        if failed:
            self.error = " ".join(map(str, failed.parse_error()))
        elif not sink.get_property("eos"):
            self.error = f"no {name} for {WAIT_S:.0f} s"
        if self.error:
            print("IMSDK:", self.error, file=sys.stderr, flush=True)

    def picture(self, buffer, sample):
        layout = self.GstVideo.buffer_get_video_meta(buffer)            # the hardware pads its lines
        w, h, stride = layout.width, layout.height, layout.stride[0]
        return np.frombuffer(buffer.extract_dup(0, stride * h), np.uint8).reshape(h, stride)[:, :3 * w].reshape(h, w, 3)

    def found(self, buffer, sample):
        return self.detector.boxes(buffer.extract_dup(0, buffer.get_size()))

    def read(self):
        stamp, picture, self.boxes = next(self.moments, (None, None, None))
        if picture is None:
            return False, None
        self.taken = (stamp + self.pipeline.get_base_time() * self.live) / 1e9
        return True, picture

    def release(self):
        self.pipeline.set_state(self.Gst.State.NULL)


# ---- sources for server.Engine

class BoardClip:
    """A server.Replay read by the board: every frame once, with the side picture of the same number."""
    live = False

    def __init__(self, replay, detector):
        self.replay, self.detector, self.lost = replay, detector, Counter()
        self.views, self.fps, self.label, self.note = replay.views, replay.fps, replay.label, replay.note

    def frames(self):
        top = Stream(clip(self.replay.folder / "overhead.mp4"), self.detector, lost=self.lost)
        side = Stream(clip(self.replay.folder / "side.mp4"))
        try:
            side_n, side_picture = -1, None
            while (shot := top.read())[0]:
                n = round(top.taken * self.fps)
                while side_n < n and (beside := side.read())[0]:
                    side_n, side_picture = round(side.taken * self.fps), beside[1]
                yield Frame(n, n / self.fps, shot[1], side_picture if side_n == n else None,
                            self.replay.frame_truth[n], top.boxes)
            if top.error or side.error:
                raise RuntimeError(f"the clip stopped: {top.error or side.error}")
        finally:
            top.release()
            side.release()


class BoardCameras(LiveCameras):
    """live.py's two cameras, opened through IMSDK."""

    def __init__(self, names, calibration, detector):
        super().__init__(names, calibration)
        self.lost = Counter()
        self.cameras["overhead"].opener = lambda name, size: Stream(camera(name, size), detector, True, self.lost)
        self.cameras["side"].opener = lambda name, size: Stream(camera(name, size), live=True)


# ---- the models

def decide(logits):
    """stack_net.decide without PyTorch: labels [n, 5] and a confidence per stack, 0 for a floating chip."""
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    labels = p.argmax(-1)
    empty = labels == 0
    floating = (empty[:, :-1] & ~empty[:, 1:]).any(1)
    return labels, np.where(floating, 0.0, p.max(-1).min(1))


class BoardModels:
    """Boxes that came with the picture, and the stack reader as ONNX (`stack_net.py onnx`) on the CPU."""
    label = None

    def __init__(self, reader):
        self.reader = cv2.dnn.readNetFromONNX(str(reader))

    def detect(self, frame):
        h, w = frame.overhead.shape[:2]
        return boxes_from_board(frame.boxes, (w, h))

    def read_stacks(self, frame, places, crops):
        found = [i for i, crop in enumerate(crops) if crop is not None]
        reads = [None] * len(crops)
        if found:
            x = np.stack([crops[i] for i in found]).transpose(0, 3, 1, 2).astype(np.float32) / 255
            self.reader.setInput(x)
            answers = self.reader.forward()                             # 5 x 4 logits, then the reader's own level
            level = round(float(answers[0, -1]), 4)
            for i, chips in zip(found, chips_from_logits(decide, answers[:, :-1].reshape(-1, 5, 4), level)):
                reads[i] = chips
        return reads
