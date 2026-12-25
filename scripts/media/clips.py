"""Short explainer clips from our own renderer, in the look of the hero (page.py).

    python scripts/media/clips.py cameras --stacks last.pth --shape 4x3 4x5 9x16 --out cameras_{shape}.mp4
    python scripts/media/clips.py training --decks DIR --tiles DIR --shape 4x3 --out training_{shape}.mp4
    ... --stills DIR        # the storyboard: a few pictures of each beat, no video

cameras: two bets look alike from above; the camera then drops to the side, where the stack reader counts them.
training: one training picture is put together with its labels, then a wall of the pictures the detector trained on.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("app", "table", "tablegen", ""))]
from page import SHAPES, Page  # noqa: E402
import compose as C  # noqa: E402
import fine as F  # noqa: E402
import render as R  # noqa: E402
import tokens as T  # noqa: E402
import typo  # noqa: E402
from rules import CHIP_VALUES  # noqa: E402



def ease(x):
    x = min(max(x, 0), 1)
    return x * x * x * (10 + x * (6 * x - 15))


def rgb(image):
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


# ---- clip 8: why two cameras

class Cameras(Page):
    """A free camera round two bets, from straight above (the overhead camera) to 15 degrees up (the side camera)."""
    BETS = {-40.0: ["red"] * 2, 40.0: ["red"] * 5}          # by y: the camera stands on the x axis
    HALF, PER_MM = 420, 5                                   # the felt: half its size in mm, pixels a mm
    HIGH, LOW = (90.0, 700.0), (15.0, 1100.0)               # degrees above the table, mm away: as on the table

    def __init__(self, shape, stacks):
        super().__init__(shape, "Rendered")
        self.wide = {"4x3": (215, 160), "16x9": (260, 190), "4x5": (175, 150), "9x16": (185, 160)}[shape]     # mm of table across the picture
        self.style = R.ChipStyle(np.random.default_rng(4), held_out=True)
        rng = np.random.default_rng(3)
        n = round(2 * self.HALF * self.PER_MM)
        grain = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.0)
        cloud = cv2.resize(rng.normal(0, 1, (9, 9)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        self.felt = np.float32([62, 98, 30]) * (1 + grain * 0.10 + cloud * 0.03)[..., None]
        for y in self.BETS:
            cv2.circle(self.felt, (n // 2, round((self.HALF - y) * self.PER_MM)), round(31 * self.PER_MM), (215, 220, 215),
                       round(1.3 * self.PER_MM), cv2.LINE_AA)
        self.reads = self.count(stacks)

    def camera(self, down, size=None, wide=None):
        """down = 0 is the overhead camera, down = 1 the side camera, both aimed between the bets."""
        size, (e0, d0), (e1, d1) = size or self.shot, self.HIGH, self.LOW
        e, dist = np.radians(e0 + (e1 - e0) * down), d0 + (d1 - d0) * down
        aim, wide = np.array([0.0, 0.0, 6.0 * down]), wide or self.wide[0] + (self.wide[1] - self.wide[0]) * down
        eye = aim + dist * np.array([np.cos(e), 0, np.sin(e)])
        return R.Camera(eye, aim, size[0] / wide * dist, size, up=(-np.sin(e), 0, np.cos(e)))

    def draw(self, cam, ss=1.5):
        sc = R.Scene(cam, np.random.default_rng(5), None, self.style, ss)
        sc.light = np.array([-0.30, 0.25, 0.92])
        sc.ambient, sc.shadow_k, sc.warm = 0.62, 0.42, np.ones(3)
        # the felt is a flat picture laid under the camera, so that it moves with the table
        k, n = self.HALF, len(self.felt)
        at = np.array([(-k, k), (k, k), (k, -k), (-k, -k)], float)
        to = sc.cam.project(np.column_stack([at, np.zeros(4)])).astype(np.float32)
        h = cv2.getPerspectiveTransform(np.float32([(0, 0), (n, 0), (n, n), (0, n)]), to)
        sc.img = cv2.warpPerspective(self.felt, h, sc.cam.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for uid, (y, chips) in enumerate(self.BETS.items(), 1):
            turn = np.random.default_rng(uid)
            sc.stack(R.Stack(0, y, chips, uid, [(*turn.normal(0, 0.45, 2), turn.uniform(0, 6.3)) for _ in chips]))
        img = cv2.resize(np.clip(sc.img, 0, 255), cam.size, interpolation=cv2.INTER_AREA)
        return np.clip(cv2.GaussianBlur(img, (0, 0), 0.5) * 1.12, 0, 255).astype(np.uint8)

    def count(self, stacks):
        """What our stack reader says about each bet, on the side camera's own 1280 x 720 picture."""
        import torch
        from observe import STACK_IN, STACK_MID_MM, STACK_MM, chips_from_logits
        from stack_net import StackNet, decide
        saved = torch.load(stacks, map_location="cpu", weights_only=False)
        reader = StackNet().eval()
        reader.load_state_dict(saved["model"])
        cam, reads = self.camera(1, (1280, 720), 1280 * 1100 / (1.53 * 1100)), {}      # film.py's side camera
        picture = self.draw(cam)
        for y in self.BETS:
            u, v = cam.project((0, y, STACK_MID_MM))
            k = STACK_MM * cam.f / np.linalg.norm(np.array([0, y, STACK_MID_MM]) - cam.eye)
            m = np.array([[STACK_IN / k, 0, STACK_IN / 2 - u * STACK_IN / k], [0, STACK_IN / k, STACK_IN / 2 - v * STACK_IN / k]])
            crop = cv2.warpAffine(picture, m, (STACK_IN, STACK_IN), flags=cv2.INTER_AREA)
            with torch.no_grad():
                logits = reader(torch.from_numpy(crop.transpose(2, 0, 1)).float()[None] / 255)
            reads[y] = chips_from_logits(decide, logits, saved["level"])[0]
        print("the stack reader says", {y: r and len(r) for y, r in reads.items()})
        if [r and len(r) for r in reads.values()] != [len(c) for c in self.BETS.values()]:
            raise SystemExit("the stack reader is wrong here: the clip would not be true")
        return reads

    def view(self, down, boxes=0.0, near=0.0):
        """near = 0 to 1 moves in a little: the picture never stands still."""
        cam = self.camera(down, wide=(self.wide[0] + (self.wide[1] - self.wide[0]) * down) * (1 - 0.12 * near))
        img = rgb(self.draw(cam))
        if boxes:
            over = img.copy()
            d = ImageDraw.Draw(over)
            for y, chips in self.reads.items():
                t = np.linspace(0, 2 * np.pi, 32)
                ring = np.column_stack([R.CHIP_R * np.cos(t), y + R.CHIP_R * np.sin(t), 0 * t])
                p = np.concatenate([cam.project(ring), cam.project(ring + (0, 0, len(chips) * R.CHIP_H))])
                (x0, y0), (x1, y1) = p.min(0) - 12, p.max(0) + 12
                d.rectangle((x0, y0, x1, y1), outline=F.AZURE, width=6)
                words, size = f"{len(chips)} chips, ${sum(CHIP_VALUES[c] for c in chips)}", 58 if self.size[0] > 1100 else 50
                w = typo.width(words, "ExtraBold", size) + 40
                mid = min(max((x0 + x1) / 2, w / 2 + 8), self.shot[0] - w / 2 - 8)
                d.rectangle((mid - w / 2, y1 + 16, mid + w / 2, y1 + 16 + size * 1.5), fill=T.INK)
                typo.put(d, (mid - w / 2 + 20, y1 + 16 + size * 1.1), words, "ExtraBold", size, T.TEXT)
            img = Image.blend(img, over, min(boxes, 1))
        return img

    def beats(self):
        count = "A side camera counts the chips"
        return [("1-above", 1.3, lambda x: self.view(0, near=x / 2), "Which bet is bigger?"),
                ("2-drop", 1.9, lambda x: self.view(ease((x - 0.2) / 0.8), near=0.5), lambda x: "From above, you can't tell" if x < 0.55 else count),
                ("3-side", 2.0, lambda x: self.view(1, boxes=x * 2.0 / 0.25, near=0.5 + x / 2), count)]


# ---- clip 9: training pictures that label themselves

class Training(Page):
    WALL = 5                                                # pictures across and down at the end
    TABLE = {"16x9": 204, "4x3": 204, "4x5": 312, "9x16": 301}         # seeds of tables that are easy to read in each shape

    def __init__(self, shape, decks, tiles):
        super().__init__(shape, "Rendered")
        self.steps, labels = self.build(self.TABLE[shape], decks)
        self.zoom = self.shot[0] / self.steps[0].shape[1]
        self.labels = sorted(labels, key=lambda b: (b[0] < C.CHIP0, b[1]))       # chips first, then from left to right
        self.steps = [rgb(cv2.resize(s, self.shot, interpolation=cv2.INTER_CUBIC)) for s in self.steps]
        self.cells, self.total = self.read(Path(tiles))
        self.cells[self.WALL ** 2 // 2] = self.marked(1)
        self.cells[17], self.cells[-1] = self.cells[-1], self.cells[17]         # a calm picture under the corner mark

    def build(self, seed, decks):
        """compose.table(), with a picture taken after every object it puts down."""
        w, h = self.shot
        k = 960 / max(w, h)
        size, steps, draw = (round(w * k / 2) * 2, round(h * k / 2) * 2), [], C.draw_world

        def photo(sc):
            img = np.clip(sc.img * sc.warm * 1.1, 0, 255).astype(np.uint8)
            steps.append(cv2.resize(img, sc.cam0.size, interpolation=cv2.INTER_AREA))

        def draw_slowly(sc, *args):
            photo(sc)
            for name in ("card", "stack", "hand"):
                setattr(sc, name, lambda thing, one=getattr(sc, name): (one(thing), photo(sc)))
            draw(sc, *args)
        C.draw_world = draw_slowly
        try:
            _, labels = C.table(seed, "train", decks, window=size, px_per_mm=2.13)
        finally:
            C.draw_world = draw
        return steps, labels

    def read(self, folder):
        """The first training pictures with their labels, cut to the shape of the shot; and how many there are in all."""
        data = json.loads((folder / "first.json").read_text())
        w, h = self.shot
        size = (640, round(640 * h / w)) if w > h else (round(640 * w / h), 640)
        x, y, cells = (640 - size[0]) // 2, (640 - size[1]) // 2, []
        for item in data["images"][:self.WALL ** 2]:
            img = rgb(cv2.imread(str(folder / item["file_name"])))
            d = ImageDraw.Draw(img)
            for a in data["annotations"]:
                if a["image_id"] == item["id"]:
                    u, v, bw, bh = a["bbox"]
                    d.rectangle((u - 2, v - 2, u + bw + 2, v + bh + 2), outline=F.AZURE, width=4)
            cells.append(img.crop((x, y, x + size[0], y + size[1])))
        return cells, data["total"][0]

    def marked(self, share):
        """The finished table with this share of its labels."""
        img = self.steps[-1].copy()
        d, plates = ImageDraw.Draw(img), []
        for name, x, y, w, h, _ in self.labels[:round(share * len(self.labels))]:
            x, y, w, h = (v * self.zoom for v in (x, y, w, h))
            d.rectangle((x - 4, y - 4, x + w + 4, y + h + 4), outline=F.AZURE, width=5)
            words, size = self.words(C.CLASSES[name]), 28
            wide = typo.width(words, "Bold", size) + 16
            left = min(max(x - 6, 0), img.width - wide)
            for top in (y - 42, y + h + 6):             # above the box or below it; no words where neither is free
                plate = left, top, left + wide, top + 38
                if 0 <= top < img.height - 100 and not any(a < plate[2] and plate[0] < c and b < plate[3] and plate[1] < e for a, b, c, e in plates):
                    plates.append(plate)
                    d.rectangle(plate, fill=T.INK)
                    typo.put(d, (left + 8, top + 29), words, "Bold", size, T.TEXT)
                    break
        return img

    @staticmethod
    def words(name):
        suits = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}
        if name == "back":
            return "face down"
        return name[5:] + " chip" if name.startswith("chip_") else f"{name[:-1]} {suits[name[-1]]}"

    def wall(self, x):
        """From the picture in the middle out to all of them."""
        n, (w, h) = self.WALL, self.shot
        k = n ** (1 - ease(x))                              # n: one picture fills the shot; 1: all of them do
        img = Image.new("RGB", self.shot, T.INK)
        for i, cell in enumerate(self.cells):
            col, row = i % n - n / 2, i // n - n / 2
            x0, y0, x1, y1 = (round(v) for v in (w / 2 + col * w / n * k, h / 2 + row * h / n * k,
                                                 w / 2 + (col + 1) * w / n * k, h / 2 + (row + 1) * h / n * k))
            if x1 > 0 and y1 > 0 and x0 < w and y0 < h:
                gap = 3 if k < n * 0.98 else 0
                img.paste(cell.resize((x1 - x0 - gap, y1 - y0 - gap), Image.Resampling.BILINEAR, reducing_gap=2.0), (x0, y0))
        return img

    def beats(self):
        last = len(self.steps) - 1
        return [("1-draw", 2.4, lambda x: self.steps[min(int(x * 1.2 * last + 0.5), last)], "Code draws a practice table"),
                ("2-label", 2.2, lambda x: self.marked(min(x * 1.5, 1)), "So it knows every card and chip"),
                ("3-wall", 2.9, lambda x: self.wall(x / 0.7), f"{self.total:,} pictures to learn from")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip", choices=["cameras", "training"])
    ap.add_argument("--stacks", help="cameras: the stack reader (last.pth)")
    ap.add_argument("--decks", help="training: the training decks (decks.py)")
    ap.add_argument("--tiles", help="training: first.json and the pictures it names, copied from the training set")
    ap.add_argument("--shape", choices=SHAPES, nargs="+", default=["4x3"])
    ap.add_argument("--out", help="with {shape} in it for several shapes")
    ap.add_argument("--stills", type=Path)
    a = ap.parse_args()
    for shape in a.shape:
        clip = Cameras(shape, a.stacks) if a.clip == "cameras" else Training(shape, a.decks, a.tiles)
        beats = clip.beats()
        print(f"{shape}: {sum(b[1] for b in beats):.1f} s")
        if not a.stills:
            clip.film(beats, a.out.format(shape=shape))
            continue
        a.stills.mkdir(parents=True, exist_ok=True)
        for name, _, picture, words in beats:
            for part, x in (("a", 0.05), ("b", 0.6), ("c", 1.0)):
                clip.page(picture(x), words(x) if callable(words) else words).save(a.stills / f"{a.clip}_{shape}_{name}{part}.png")


if __name__ == "__main__":
    main()
