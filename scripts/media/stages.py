"""What the app does with a moment, step by step, each with its real output: detector, side crops, stack reader, ledger, drawn table.

    python scripts/media/stages.py --replay samples/late-chip --boxes samples/late-chip/boxes.jsonl --stacks models/stack.onnx \\
        --at 3.1 --spot 2 --shape 4x3 --out stages_{shape}.mp4
    python scripts/media/stages.py ... --stills DIR

Needs playwright and Google Chrome: the last picture is the app's own drawing of the table.
"""
import argparse
import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("app", "table", "board"))]
from story import cut, frame, smooth, window  # noqa: E402
from page import SHAPES, Page  # noqa: E402
import fine as F  # noqa: E402
import server  # noqa: E402
import tokens as T  # noqa: E402
import typo  # noqa: E402
from imsdk_source import BoardModels  # noqa: E402
from layout import Layout  # noqa: E402
from observe import crop_window  # noqa: E402
from rules import CHIP_VALUES, chips_value  # noqa: E402

LABELS = {"AI-generated": "AI-generated", "rendered": "Rendered"}


def play(replay, boxes, stacks, at, settled):
    """The app up to second `at`: its source, the frame, the detector's boxes and what the ledger was told; then the screen at
    second `settled`, because the ledger only believes what it has seen for 0.4 s."""
    source = server.Replay(replay, boxes=boxes)
    engine = server.Engine(source, BoardModels(stacks), fast=True, loop=False, find_hands=True)
    kept, moment, observe = {}, None, engine.observer.observe
    engine.observer.observe = lambda f: kept.update(obs=observe(f)) or kept["obs"]
    for f in source.frames():
        engine.process(f, f.t)
        if f.t >= at and not moment:
            moment = f, engine.models.detect(f), kept["obs"]
        if f.t >= settled:
            return source, *moment, engine.screen(f.t)[1]
    raise SystemExit("the clip is shorter than --at")


def drawn(engine_state, size):
    """The app's own picture of the table, as large as asked."""
    from playwright.sync_api import sync_playwright
    idle = type("Idle", (), {"stopping": False})()
    web = server.serve(idle, 0)
    with sync_playwright() as p:
        page = p.chromium.launch(channel="chrome").new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=3)
        page.goto(f"http://127.0.0.1:{web.server_address[1]}/?still")
        page.evaluate("async s => window.still(s, 'data:image/gif;base64,R0lGODlhAQABAAAAACw=', null)", engine_state)
        shot = page.locator("#twin").screenshot(type="png")
    web.shutdown()
    img = Image.open(io.BytesIO(shot)).convert("RGB")
    k = max(size[0] / img.width, size[1] / img.height)
    img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    return img


class Stages(Page):
    TIME = {"find": 2.2, "side": 1.8, "read": 2.0, "book": 2.0, "draw": 1.8}

    def __init__(self, shape, moment, spot):
        self.source, self.moment, self.boxes, self.obs, self.state = moment
        super().__init__(shape, LABELS.get(self.source.truth["data"], self.source.truth["data"]))
        self.views, self.spot = self.source.views, spot
        self.wide = self.shot[0] > 1.2 * self.shot[1]
        self.spots = [s for s in self.state["picture"]["spots"] if any(c["spot"] == s["number"] for c in self.state["picture"]["cards"])]
        self.stacks = sorted((s for s in self.obs["stacks"] if s["chips"]), key=lambda s: s["x"])
        twin = drawn(self.state, (self.shot[0] * 2, self.shot[1] * 2))
        self.twin = cv2.cvtColor(np.asarray(twin), cv2.COLOR_RGB2BGR)[6:-6, 6:-6]       # without its thin frame

    def above(self, x):
        """The detector's boxes, from left to right."""
        img = self.moment.overhead
        h, w = img.shape[:2]
        aspect = self.shot[0] / self.shot[1]
        centers = np.array([b.center for b in self.boxes])
        mid = (centers.min(0) + centers.max(0)) / 2
        if not self.wide:                               # a narrow picture shows the chosen spot whole, not two halves
            mid[0] = self.views["overhead"].px(*self.place(self.spot))[0] + 20
        win = window(mid, w, aspect, (w, h))
        out, k = cut(img, win, self.shot), self.shot[0] / win[2]
        names = sorted((b for b in self.boxes if win[0] <= b.x and b.x + b.w <= win[0] + win[2]), key=lambda b: b.x)
        d = ImageDraw.Draw(out)
        for b in names[:int(min(x / 0.7, 1) * len(names) + 0.5)]:
            box = [(v - win[i % 2]) * k for i, v in enumerate((b.x - 3, b.y - 3, b.x + b.w + 3, b.y + b.h + 3))]
            d.rectangle(box, outline=F.AZURE, width=5)
            word = b.name.replace("chip_", "") + (" chip" if b.name.startswith("chip") else "")
            self.plate(out, word, 30, box[0] - 2, box[1] - 46)
        return self.camera(out, "Top camera")

    def side(self, x):
        """The square the stack reader gets for every bet."""
        view, img = self.views["side"], self.moment.side
        squares = [crop_window(view, s["x"], s["y"]) for s in self.stacks]
        mid = np.mean([(a + s / 2, b + s / 2) for a, b, s in squares], 0)
        h, w = img.shape[:2]
        win = window(mid, w * (0.95 - 0.08 * x), self.shot[0] / self.shot[1], (w, h))
        out, k = cut(img, win, self.shot), self.shot[0] / win[2]
        for n, (a, b, s) in enumerate(squares):
            if x * len(squares) >= n * 0.5:
                frame(ImageDraw.Draw(out), [(v - win[i % 2]) * k for i, v in enumerate((a, b, a + s, b + s))], F.AZURE, 6)
        return self.camera(out, "Side camera")

    def slots(self, x):
        """One bet's square beside the reader's five answers."""
        stack = self.at(self.stacks, self.spot)
        a, b, s = crop_window(self.views["side"], stack["x"], stack["y"])
        out = Image.new("RGB", self.shot, T.INK)
        size = round(self.shot[1] * 0.74) if self.wide else round(self.shot[0] * 0.44)
        left = (self.shot[0] - 2 * size - 60) / 2
        y = (self.shot[1] - size) / 2 - 10
        out.paste(cut(self.moment.side, (a, b, s, s), (size, size)), (round(left), round(y)))
        d, row, x0 = ImageDraw.Draw(out), size / 5, left + size + 60
        shown = int(min(x / 0.55, 1) * 5 + 0.01)
        for i in range(5):
            low = y + size - i * row
            here = i < shown and i < len(stack["chips"])
            d.rectangle((x0, low - row + 8, x0 + size, low), outline=F.AZURE if here else T.LINE, width=6 if here else 3)
            if i < shown:
                word = stack["chips"][i] if here else "empty"
                typo.put(d, (x0 + 26, low - row * 0.33), f"{i + 1}   {word}", "ExtraBold" if here else "SemiBold", round(row * 0.36), T.TEXT if here else T.TEXT_2)
                if here:
                    worth = f"${CHIP_VALUES[word]}"
                    typo.put(d, (x0 + size - 26 - typo.width(worth, "ExtraBold", round(row * 0.36)), low - row * 0.33), worth, "ExtraBold", round(row * 0.36), T.TEXT)
        return out

    @staticmethod
    def place(spot):
        bet = Layout().spot(spot).bet
        return bet.x, bet.y

    def at(self, stacks, spot):
        """The stack in that spot's bet circle. None there: the clip would not be true, so stop."""
        x, y = self.place(spot)
        near = [s for s in stacks if np.hypot(s["x"] - x, s["y"] - y) < 45 and s["chips"]]
        if not near:
            raise SystemExit(f"no bet can be read at spot {spot} at this moment: choose another --at")
        return near[0]

    def book(self, x):
        """What the ledger holds: every hand's sum and every bet."""
        out = Image.new("RGB", self.shot, T.INK)
        d, n = ImageDraw.Draw(out), len(self.spots)
        big = 76 if self.wide else 62
        high = min(self.shot[1] / (n + 0.4), 300)
        y = (self.shot[1] - n * high) / 2
        for i, s in enumerate(self.spots):
            if x < i * 0.3:
                break
            faces = [c["face"][:-1] for c in self.state["picture"]["cards"] if c["spot"] == s["number"]]
            bet = self.at(self.state["picture"]["stacks"], s["number"])
            top = y + i * high
            typo.put(d, (self.left, top + 56), f"Spot {s['number']}", "SemiBold", 40, T.TEXT_2)
            typo.put(d, (self.left, top + 56 + big * 1.25), " + ".join(faces) + f" = {s['total']}", "ExtraBold", big, T.TEXT)
            words = f"Bet: ${chips_value(bet['chips'])}"
            typo.put(d, (self.shot[0] - self.right - typo.width(words, "ExtraBold", big), top + 56 + big * 1.25), words, "ExtraBold", big, T.TEXT)
            d.line((self.left, top + high - 24, self.shot[0] - self.right, top + high - 24), fill=T.LINE, width=3)
        return out

    def table(self, x):
        """The played spots and their bets, whole, with room under them for the tiny label and the mark. Units: the drawing is 1200 wide."""
        (w, h), k = self.shot, self.twin.shape[1] / 1200
        free = 1 - (130 if self.wide else 110) / h
        wide = 1200 if w > 2 * h else max(720, 430 / free * w / h)          # 16:9 shows the whole table
        wide *= 1.05 - 0.05 * smooth(0, 1, x)
        high = wide * h / w
        left = (1200 - wide) / 2 if w > 2 * h else max(400 - wide / 2, 0)
        return cut(self.twin, [v * k for v in (left, 655 - high * free, wide, high)], self.shot)

    def beats(self):
        t = self.TIME
        return [("1-find", t["find"], self.above, "The NPU finds every card corner and chip"),
                ("2-side", t["side"], self.side, "A side camera looks at each bet"),
                ("3-read", t["read"], self.slots, "A small network reads the stack, chip by chip"),
                ("4-book", t["book"], self.book, "The ledger adds up the cards and holds the bets"),
                ("5-draw", t["draw"], self.table, "And the table is drawn from the ledger")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--stacks", required=True)
    ap.add_argument("--at", type=float, required=True, help="the second to take apart: no hand in the picture")
    ap.add_argument("--settled", type=float, help="the second at which the ledger is asked, 0.4 s after --at or later")
    ap.add_argument("--spot", type=int, default=2, help="whose stack to show")
    ap.add_argument("--shape", choices=SHAPES, nargs="+", default=["4x3"])
    ap.add_argument("--out")
    ap.add_argument("--stills", type=Path)
    a = ap.parse_args()
    moment = play(a.replay, a.boxes, a.stacks, a.at, a.settled or a.at + 0.4)
    for shape in a.shape:
        clip = Stages(shape, moment, a.spot)
        beats = clip.beats()
        if not a.stills:
            clip.film(beats, a.out.format(shape=shape))
            print(f"{shape}: {sum(b[1] for b in beats):.1f} s")
            continue
        a.stills.mkdir(parents=True, exist_ok=True)
        for name, _, picture, words in beats:
            clip.page(picture(0.9), words).save(a.stills / f"stages_{shape}_{name}.png")


if __name__ == "__main__":
    main()
