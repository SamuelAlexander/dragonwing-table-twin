"""From detector boxes to what the ledger reads: cards, stacks and hands in table millimeters.

    observer = Observer(overhead_view, side_view, models, hands)
    obs = observer.observe(frame)               # goes straight into Ledger.step

The overhead camera says what lies where. For every chip box the matching square of the side
camera's picture goes to the stack reader, because five chips look like one from above.

Calibration is a JSON file with four or more table points per camera, not all on one line:

    {"overhead": {"size": [1920, 1080], "points": [[x_mm, y_mm, x_px, y_px], ...]},
     "side":     {"size": [1280, 720],  "points": [...]}}

To make one by clicking the points in a still from each camera:

    python scripts/app/observe.py --image overhead.png --camera overhead --out calibration.json \\
        --at="-320,115 320,115 320,-195 -320,-195"
"""
import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
STACK_IN, STACK_MM = 96, 62.0       # as compose.py frames its crops (a test compares them)
STACK_MID_MM = 5 * 3.3 / 2          # the crop's center: half the height of five chips
COLORS = ("red", "green", "black")
CHIP_BOX_MM = 20.0                  # two chip boxes closer than this are one stack
INDEX_BOX_MM = 8.0                  # two card boxes closer than this are one printed corner


# ---- the cameras

class View:
    """One fixed camera and the flat table: `to_px` is the 3x3 homography from mm to pixels."""

    def __init__(self, to_px, size, focal_px=None):
        self.to_px = np.asarray(to_px, float).reshape(3, 3)
        self.to_mm = np.linalg.inv(self.to_px)
        self.size = tuple(int(v) for v in size)
        self.focal_px = focal_px
        self._pose = None

    @classmethod
    def from_points(cls, points, size, focal_px=None):
        """Points are [x_mm, y_mm, x_px, y_px]: four or more, spread over the table."""
        p = np.asarray(points, float).reshape(-1, 4)
        if len(p) < 4:
            raise ValueError(f"calibration needs four or more table points, not {len(p)}")
        spread = np.linalg.svd(p[:, :2] - p[:, :2].mean(0), compute_uv=False)
        if spread[1] < 0.05 * spread[0]:
            raise ValueError("the calibration points lie on one line: add points above or below it")
        h, _ = cv2.findHomography(p[:, :2], p[:, 2:])
        if h is None:
            raise ValueError("no homography fits these calibration points")
        view = cls(h, size, focal_px)
        worst = max(math.dist(view.mm(*uv), xy) for xy, uv in zip(p[:, :2], p[:, 2:]))
        if worst > 10:
            raise ValueError(f"the calibration points disagree by {worst:.0f} mm: is one swapped?")
        return view

    @classmethod
    def from_dict(cls, data):
        if "points" in data:
            return cls.from_points(data["points"], data["size"], data.get("focal_px"))
        return cls(data["homography"], data["size"], data.get("focal_px"))

    def px(self, x, y):
        u, v, w = self.to_px @ (x, y, 1.0)
        return u / w, v / w

    def mm(self, u, v):
        x, y, w = self.to_mm @ (u, v, 1.0)
        return x / w, y / w

    def pose(self):
        """(f, [r1 r2 r3 t]), recovered from the homography. Needs a slanted view or `focal_px`."""
        if self._pose is None:
            h = np.array([[1, 0, -self.size[0] / 2], [0, 1, -self.size[1] / 2], [0, 0, 1]]) @ self.to_px
            h /= np.linalg.norm(h[:, :2])
            f = self.focal_px
            if not f:                   # the table's x and y axes are square and equally long
                (a1, b1, c1), (a2, b2, c2) = h[:, 0], h[:, 1]
                left = np.array([a1 * a2 + b1 * b2, a1 ** 2 + b1 ** 2 - a2 ** 2 - b2 ** 2])
                right = -np.array([c1 * c2, c1 ** 2 - c2 ** 2])
                g = float(left @ right) / max(float(left @ left), 1e-30)
                if g <= 0:
                    raise ValueError('this camera\'s focal length cannot be worked out: give "focal_px"')
                f = g ** -0.5
            m = np.diag([1 / f, 1 / f, 1]) @ h
            m /= (np.linalg.norm(m[:, 0]) + np.linalg.norm(m[:, 1])) / 2
            if m[2, 2] < 0:             # the table lies in front of the camera
                m = -m
            self._pose = f, np.column_stack([m[:, 0], m[:, 1], np.cross(m[:, 0], m[:, 1]), m[:, 2]])
        return self._pose

    def project(self, x, y, z):
        """(u, v, pixels per mm) of a point z mm above the table."""
        f, m = self.pose()
        a, b, depth = m @ (x, y, z, 1.0)
        return a / depth * f + self.size[0] / 2, b / depth * f + self.size[1] / 2, f / depth


def load_calibration(path):
    data = json.loads(Path(path).read_text())
    return {name: View.from_dict(data[name]) for name in ("overhead", "side") if name in data}


def crop_window(view, x, y):
    """(left, top, side) of the square that shows a stack at (x, y): 62 mm of table width."""
    u, v, ppm = view.project(x, y, STACK_MID_MM)
    side = STACK_MM * ppm
    return u - side / 2, v - side / 2, int(round(side))


def stack_crop(image, view, x, y):
    """The stack reader's input, 96 x 96 BGR, or None when the stack is not in the picture."""
    left, top, k = crop_window(view, x, y)
    h, w = image.shape[:2]
    if k < 8 or not (0 <= left + k / 2 < w and 0 <= top + k / 2 < h):
        return None
    window = cv2.warpAffine(image, np.array([[1, 0, left], [0, 1, top]], float), (k, k),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(window, (STACK_IN, STACK_IN), interpolation=cv2.INTER_LINEAR)


# ---- the models

@dataclass
class Box:
    """One detection in overhead pixels: top left corner, width, height; score 0 to 1."""
    name: str
    score: float
    x: float
    y: float
    w: float
    h: float

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2


def boxes_from_board(boxes, size):
    """One line of decode_video.py: [label, percent, x, y, w, h], positions from 0 to 1."""
    w, h = size
    return [Box(name, score / 100, x * w, y * h, bw * w, bh * h) for name, score, x, y, bw, bh in boxes]


@dataclass
class Frame:
    """What a source hands over for one moment."""
    n: int
    t: float
    overhead: np.ndarray
    side: np.ndarray = None
    truth: dict = field(default_factory=dict)       # only a replay has it
    boxes: list = None                              # only the board has it: its detector sits in the source


class OracleModels:
    """Known answers in place of both networks. The rest of the app can't tell the difference."""
    label = "Test input: known answers"
    SEEN_SIDE = 0.6                 # share of a stack the side camera must see, as in film.py

    def detect(self, frame):
        return [Box(name, 0.99, *xywh) for name, *xywh in frame.truth["boxes"]]          # see server.Replay

    def read_stacks(self, frame, places, crops):
        reads = []
        for (x, y), crop in zip(places, crops):
            stack = min(frame.truth["stacks"], key=lambda s: math.hypot(s["x"] - x, s["y"] - y), default=None)
            known = stack and crop is not None and math.hypot(stack["x"] - x, stack["y"] - y) < CHIP_BOX_MM
            seen = known and stack.get("visible_side", 1) >= self.SEEN_SIDE
            reads.append(list(stack["chips"]) if seen else None)
        return reads


class TorchModels:
    """The trained networks in PyTorch: DIR/s/last.pth and DIR/stack/last.pth, as train.sh saves them."""
    label = None

    def __init__(self, folder, yolox, conf=0.4):
        import torch
        sys.path.insert(0, str(SCRIPTS))
        from eval_detector import decode
        from stack_net import StackNet, decide, device
        from train_detector import build
        self.torch, self.decode, self.decide, self.conf = torch, decode, decide, conf
        self.device = device()
        self.names = [c["label"] for c in json.loads((SCRIPTS.parent / "models/table_labels.json").read_text())]
        saved = torch.load(Path(folder) / "s/last.pth", map_location="cpu", weights_only=False)
        self.detector = build(yolox)
        self.detector.load_state_dict(saved["model"])
        self.detector.to(self.device).eval()
        saved = torch.load(Path(folder) / "stack/last.pth", map_location="cpu", weights_only=False)
        self.reader, self.level = StackNet(), saved["level"]
        self.reader.load_state_dict(saved["model"])
        self.reader.to(self.device).eval()

    def detect(self, frame):
        img = frame.overhead
        h, w = img.shape[:2]
        pad = np.full((-(-h // 32) * 32, -(-w // 32) * 32, 3), 114, np.uint8)
        pad[:h, :w] = img
        with self.torch.no_grad():
            x = self.torch.from_numpy(pad.transpose(2, 0, 1)).float()[None].to(self.device)
            raw = self.detector(x)[0].float().cpu().numpy()
        boxes, scores, classes = self.decode(raw, self.conf)
        return [Box(self.names[c], float(s), float(x0), float(y0), float(x1 - x0), float(y1 - y0))
                for (x0, y0, x1, y1), s, c in zip(boxes, scores, classes)]

    def read_stacks(self, frame, places, crops):
        found = [i for i, crop in enumerate(crops) if crop is not None]
        reads = [None] * len(crops)
        if found:
            x = self.torch.from_numpy(np.stack([crops[i] for i in found])).permute(0, 3, 1, 2)
            with self.torch.no_grad():
                logits = self.reader(x.to(self.device).float() / 255).float().cpu()
            for i, chips in zip(found, chips_from_logits(self.decide, logits, self.level)):
                reads[i] = chips
        return reads


def chips_from_logits(decide, logits, level):
    """Color names bottom to top per stack, or None: below the saved level is "not sure"."""
    labels, conf = decide(logits)
    # The overhead camera saw a chip, so a reader that sees none is not an answer either.
    return [[COLORS[k - 1] for k in row if k] or None if c >= level else None
            for row, c in zip(labels.tolist(), conf.tolist())]


# ---- one frame

def merge(found, closer_than):
    """The best-scored item of every group that lies closer than this."""
    kept = []
    for item in sorted(found, key=lambda i: -i["conf"]):
        if all(math.hypot(item["x"] - k["x"], item["y"] - k["y"]) >= closer_than for k in kept):
            kept.append(item)
    return kept


class Observer:
    """`models` finds boxes and reads stacks. `hands` maps a frame to discs in mm: x, y, r."""

    def __init__(self, overhead, side, models, hands):
        self.overhead, self.side, self.models, self.hands = overhead, side, models, hands

    def observe(self, frame):
        cards, backs, chips = [], [], []
        for box in self.models.detect(frame):
            x, y = self.overhead.mm(*box.center)
            item = {"x": x, "y": y, "conf": box.score}
            if box.name.startswith("chip_"):
                chips.append(item)
            elif box.name == "back":
                backs.append(item)
            else:
                cards.append({"face": box.name, **item})
        chips = merge(chips, CHIP_BOX_MM)
        places = [(c["x"], c["y"]) for c in chips]
        side = frame.side if self.side else None
        crops = [None if side is None else stack_crop(side, self.side, *p) for p in places]
        reads = self.models.read_stacks(frame, places, crops)
        return {"t": frame.t, "cards": merge(cards, INDEX_BOX_MM), "backs": merge(backs, CHIP_BOX_MM),
                "stacks": [{"x": x, "y": y, "chips": read} for (x, y), read in zip(places, reads)],
                "hands": list(self.hands(frame))}


# ---- calibration by hand

def click(image, at):
    """Shows the still; one click per table point, in the order given."""
    img, clicked = image.copy(), []

    def on_mouse(event, u, v, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < len(at):
            clicked.append([*at[len(clicked)], u, v])
            cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
    cv2.namedWindow("calibration")
    cv2.setMouseCallback("calibration", on_mouse)
    while len(clicked) < len(at):
        cv2.setWindowTitle("calibration", "Click the table point x, y = {:g}, {:g} mm".format(*at[len(clicked)]))
        cv2.imshow("calibration", img)
        if cv2.waitKey(20) == 27:
            raise SystemExit("stopped, nothing saved")
    cv2.destroyAllWindows()
    return clicked


def main():
    ap = argparse.ArgumentParser(description="Calibrate one camera by clicking known table points.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--camera", choices=["overhead", "side"], required=True)
    ap.add_argument("--at", required=True, help='table points in mm, "x,y x,y ...", four or more')
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    at = [tuple(map(float, p.split(","))) for p in a.at.split()]
    image = cv2.imread(a.image)
    if image is None:
        raise SystemExit(f"cannot read {a.image}")
    size = [image.shape[1], image.shape[0]]
    points = click(image, at)
    View.from_points(points, size)                  # refuses a bad set
    data = json.loads(a.out.read_text()) if a.out.exists() else {}
    data[a.camera] = {"size": size, "points": points}
    a.out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{a.camera}: {len(points)} points saved to {a.out}")


if __name__ == "__main__":
    main()
