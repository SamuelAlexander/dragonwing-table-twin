"""The hero as a story a newcomer can follow: a hand of 21, closed bets, and a bet that grows all the same.

    python scripts/media/story.py --replay DIR --oracle --stacks last.pth --shape 4x3 4x5 9x16 --out hero_{shape}.mp4
    python scripts/media/story.py ... --models runs         # with the trained detector's own boxes
    python scripts/media/story.py ... --stills DIR          # the storyboard: a few pictures of each beat, no video

Everything drawn on the pictures comes from the app at that frame, from the engine that runs behind the live page: a box
and a name per card corner, the stack reader's five answers, the hand's total and the alert. The box round the chips shows
where the app has the stack and how many chips it counts; the reader itself reads a larger square round it (crop_window).
The hand moves at its real speed. Only the framing and the sentences are chosen here.
--stills is for testing the story on people before rendering it. --seen FILE keeps the app's answers for the next run:
delete it when the networks or the clip change.
"""
import argparse
import math
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "app"), str(HERE.parents[0] / "table"), str(HERE.parents[0]),
                os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio")) + "/brand"]
import server  # noqa: E402
import tokens as T  # noqa: E402
import fine as F  # noqa: E402
import typo  # noqa: E402
from observe import OracleModels, TorchModels, crop_window  # noqa: E402
from page import SHAPES, Page  # noqa: E402
from record import with_stack_reader  # noqa: E402
from rules import CHIP_VALUES  # noqa: E402

CHIP_H, ROOM = 3.3, 22.0        # mm: a chip's height; its radius, 19.5, and some room, as the chips of a stack lie a little askew


def stack_box(view, x, y, count):
    """(left, top, right, bottom) in the camera's pixels, tight round a stack of `count` chips at (x, y)."""
    ring = [(x + ROOM * math.cos(a), y + ROOM * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
    points = np.array([view.project(u, v, z)[:2] for u, v in ring for z in (0, max(count, 1) * CHIP_H + 1)])
    return *points.min(0), *points.max(0)


def frame(d, box, color, width):
    """The line lies outside the box, so a thick one covers nothing of what is in it."""
    d.rectangle((box[0] - width, box[1] - width, box[2] + width, box[3] + width), outline=color, width=width)


def run(engine):
    """Plays the clip through the app. Returns the alert, the bettor's total, and what the app saw in every frame."""
    seen = []
    detect, observe = engine.models.detect, engine.observer.observe
    engine.models.detect = lambda f: seen.append({"boxes": detect(f)}) or seen[-1]["boxes"]

    def keep(frame):
        obs = observe(frame)
        seen[-1].update(stacks=obs["stacks"], hands=obs["hands"])
        return obs
    engine.observer.observe = keep
    for f in engine.source.frames():
        engine.process(f, f.t)
    if len(engine.alerts) != 1 or engine.alerts[0]["type"] != "late_bet" or len(engine.alerts[0]["detail"]["new"]) != 3:
        raise SystemExit(f"the story needs a clip with one late bet, a third chip, not {[a['type'] for a in engine.alerts]}")
    late = engine.alerts[0]
    return late, next(s for s in engine.director.live.picture["spots"] if s["number"] == late["spot"])["total"], seen


def window(center, width, aspect, size):
    """A crop of that width and shape with the point in the middle, moved inside the picture if it must be."""
    w = min(width, size[0], size[1] * aspect)
    h = w / aspect
    x = min(max(center[0] - w / 2, 0), size[0] - w)
    y = min(max(center[1] - h / 2, 0), size[1] - h)
    return x, y, w, h


def cut(image, win, size):
    x, y, w, _ = win
    k = size[0] / w
    m = np.array([[k, 0, -k * x], [0, k, -k * y]])
    out = cv2.warpAffine(image, m, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def smooth(a, b, x):
    x = min(max(x, 0), 1)
    return a + (b - a) * x * x * (3 - 2 * x)


class Story(Page):
    SUITS = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}
    # seconds of each line; the pictures move at their own speed inside them. The hand's line changes when the count does.
    TIME = {"cards": 1.8, "add": 1.6, "closed": 1.5, "count": 1.6, "hand": 3.2, "pair": 1.6, "alert": 2.2}
    HOLD = 0.95                                         # the side view waits this long for the hand

    def __init__(self, source, answers, shape):
        super().__init__(shape, "AI-generated", deep=True)
        self.frames, (self.late, self.total, self.seen) = list(source.frames()), answers
        self.wide = self.shot[0] > 1.2 * self.shot[1]
        self.across = 0.31 if self.wide else 0.27       # where in the picture the bet lies while it is counted
        self.views, place = source.views, self.late["place"]
        self.at = place["x"], place["y"]
        self.start, self.clear = self.late["t_event"] - 0.85, self.late["t_event"] + 0.85      # no hand near in either
        said = self.late["detail"]
        self.old, self.new, self.worth = len(said["old"]), len(said["new"]), (said["old_value"], said["new_value"])
        # the picture for the view from above: just before the hand that brings the chip comes in
        self.calm = max(i for i, s in enumerate(self.seen) if not s["hands"] and self.frames[i].t < self.late["t_event"]) - 2
        self.reads = self.answers()
        self.cards = self.hand()

    # -- what the app saw

    def index(self, t):
        return min(range(len(self.frames)), key=lambda i: abs(self.frames[i].t - t))

    def answers(self):
        """Per frame, the stack reader's last sure answer at the bet (it says "not sure" while fingers let go of a chip)."""
        out = []
        for seen in self.seen:
            near = [s for s in seen["stacks"] if np.hypot(s["x"] - self.at[0], s["y"] - self.at[1]) < 20 and s["chips"]]
            out.append(near[0]["chips"] if near else out[-1] if out else [])
        return out

    def hand(self):
        """The detector's boxes on the bettor's cards, in the last picture without a hand: the upper corner of each card, left to right."""
        view, (x, y), cards = self.views["overhead"], self.at, {}
        for b in self.seen[self.calm]["boxes"]:
            u, v = view.mm(*b.center)
            if b.name[-1] in self.SUITS and abs(u - x) < 100 and y < v and (b.name not in cards or b.y < cards[b.name].y):
                cards[b.name] = b
        return sorted(cards.values(), key=lambda b: b.x)

    # -- the two pictures

    def above(self, cards=0, added=0, push=0.0, creep=0.0):
        """One player from above, the rest dimmed: the first `cards` boxes, and the first `added` of them summed up.

        push = 1 ends close on the chips, where the side view then shows them: the two views join there. creep = 0 to 1
        moves in a little, so that the picture never stands still."""
        view, (x, y) = self.views["overhead"], self.at
        aspect = self.shot[0] / self.shot[1]
        far = window(view.px(x + 40, y + (172 if self.wide else 165 if self.tall else 160)), (960 if aspect > 2 else 760 if self.wide else 500 if self.tall else 520) * (1 - 0.09 * creep), aspect, view.size)
        close, (u, v) = 480 if self.wide else 345, view.px(x, y)
        near = window((u + (0.5 - self.across) * close, v), close, aspect, view.size)
        if self.tall:                                   # the chips stay above the phone's buttons; the camera's picture may end below them
            near = near[0], v - 0.58 * near[3], *near[2:]
        win = tuple(smooth(a, b, push) for a, b in zip(far, near))
        img, k = cut(self.frames[self.calm].overhead, win, self.shot), self.shot[0] / win[2]
        shade = Image.new("L", self.shot, 110)
        x0, x1 = ((view.px(mx, 0)[0] - win[0]) * k for mx in (x - 66, x + 122))
        ImageDraw.Draw(shade).rectangle((x0, 0, x1, self.shot[1]), fill=0)
        img.paste(Image.new("RGB", self.shot, T.INK), (0, 0), shade.filter(ImageFilter.GaussianBlur(40)))
        end = round((view.size[1] - win[1]) * k)        # the picture fades out where the camera's ends
        if end < self.shot[1]:
            fade = np.clip((np.arange(self.shot[1]) - end + 170) / 160, 0, 1) * 255
            img.paste(Image.new("RGB", self.shot, T.INK), (0, 0), Image.fromarray(np.repeat(fade.astype(np.uint8)[:, None], self.shot[0], 1)))
        d = ImageDraw.Draw(img)
        for b in self.cards[:cards]:
            left, top, right, low = ((v - win[i % 2]) * k for i, v in enumerate((b.x - 5, b.y - 5, b.x + b.w + 5, b.y + b.h + 5)))
            d.rectangle((left, top, right, low), outline=F.AZURE, width=6)
            self.plate(img, f"{b.name[:-1]} {self.SUITS[b.name[-1]]}", 40, left - 3, top - 66)
        if added:
            words = " + ".join(b.name[:-1] for b in self.cards[:added]) + (f" = {self.total}" if added == len(self.cards) else "")
            self.plate(img, words, 76 if self.wide else 68, self.shot[0] / 2, self.clear_foot - (150 if self.wide else 118 if self.tall else 250), middle=True)
        return img

    def side(self, t, shot, wide, across=0.5):
        """(picture, middle, box): the bet from the side at `across` of the picture, the height of five chips' middle in it, and
        the box round the chips the app counts."""
        view, aspect = self.views["side"], shot[0] / shot[1]
        left, top, side = crop_window(view, *self.at)
        x, y, w, h = window((left + side / 2 + (0.5 - across) * wide, top + side / 2), wide, aspect, view.size)
        k = shot[0] / w
        i = self.index(t)
        box = stack_box(view, *self.at, len(self.reads[i]))
        return cut(self.frames[i].side, (x, y, w, h), shot), (top + side / 2 - y) * k, [(v - (x, y)[n % 2]) * k for n, v in enumerate(box)]

    def counting(self, t, creep, shown=5, locked=False):
        """The side view, a box round the chips, and the stack reader's answer: five places, bottom to top, `shown` of them filled in.

        locked: the ledger holds the bet it had when betting closed, and says so."""
        chips = self.reads[self.index(t)][:shown]
        late = len(chips) > self.old
        img, middle, box = self.side(t, self.shot, (500 if self.wide else 440) * (1 - 0.12 * creep), self.across)
        d, col = ImageDraw.Draw(img), T.ALERT if late else F.AZURE
        w, h = (400, 78) if self.wide else (360, 74)
        x = self.shot[0] - w - (110 if self.wide else 140 if self.tall else 60)
        foot = middle + 2.5 * h
        d.line((box[2], (box[1] + box[3]) / 2, x - 16, (box[1] + box[3]) / 2), fill=col, width=6)
        frame(d, box, col, 10 if late else 6)
        d.rectangle((x - 16, foot - 5 * h - 78, x + w + 16, foot + 16), fill=T.INK)
        typo.put(d, (x, foot - 5 * h - 26), f"Locked: {self.old} chips" if locked else "Chips it counts", "SemiBold", 40, T.TEXT)
        for i in range(5):
            top = foot - (i + 1) * h + 5
            here, new = i < len(chips), i >= self.old
            d.rectangle((x, top, x + w, top + h - 10), outline=(T.ALERT if new else F.AZURE) if here else T.LINE, width=5 if here else 3,
                        fill=T.ALERT_FILL if here and new else None)
            if here:
                typo.put(d, (x + 24, top + h * 0.6), f"{i + 1}   {chips[i]}", "ExtraBold", 46, T.TEXT)
                worth = f"${CHIP_VALUES[chips[i]]}"
                typo.put(d, (x + w - 24 - typo.width(worth, "ExtraBold", 46), top + h * 0.6), worth, "ExtraBold", 46, T.TEXT)
        return img

    def both(self, creep, arrived, beat=0.0):
        """The bet before and after, side by side; the second slides in as `arrived` goes to 1, and its frame swells with `beat`."""
        (w, h), img, gap = self.shot, Image.new("RGB", self.shot, T.INK), 10
        size = ((w - gap) // 2, h)
        for late, t, words, at in ((False, self.start, f"Before: ${self.worth[0]}", 0),
                                   (True, self.clear, f"After: ${self.worth[1]}", round(w - size[0] * smooth(0, 1, arrived)))):
            part, _, box = self.side(t, size, (250 if self.wide else 212) * (1 - 0.1 * creep), 0.46 if late and self.tall else 0.5)
            frame(ImageDraw.Draw(part), box, T.ALERT if late else F.AZURE, round(10 + 14 * beat) if late else 6)
            self.plate(part, words, 62 if self.wide else 54, (box[0] + box[2]) / 2, box[3] + 40, middle=True)
            img.paste(part, (at, 0))
        return img

    # -- the story

    def beats(self):
        """(name, seconds, picture at x from 0 to 1, words). Short lines, and something moves in every one of them."""
        n, top, side, time = len(self.cards), "Top camera", "Side camera", self.TIME

        def read(x):                                    # one card after another
            return self.camera(self.above(min(int(x * time["cards"] / 0.32), n), creep=x * 0.55), top)

        def add(x):                                     # and up goes the sum
            return self.camera(self.above(n, added=min(int(x * time["add"] / 0.25) + 1, n), creep=0.55 + x * 0.45), top)

        def shut(x):
            return self.camera(self.above(push=min(x * time["closed"] / 0.75, 1), creep=1), top)

        def count(x):                                   # the first 0.25 s melt out of the view from above
            s = x * time["count"]
            mix, img = s / 0.25, self.counting(self.start, x * 0.35, shown=int(max(s - 0.3, 0) / 0.3))
            return self.camera(img if mix >= 1 else Image.blend(self.above(push=1), img, mix), side)

        def at(x):                                      # real speed: a second of video is a second of the clip
            return min(self.start + max(x * time["hand"] - self.HOLD, 0), self.clear)

        def hand(x):
            return self.camera(self.counting(at(x), 0.35 + x * 0.65, locked=True), side)

        def said(x):
            return f"The app locks in {self.old} chips" if len(self.reads[self.index(at(x))]) == self.old else "It spots a third chip"

        def pair(x):
            return self.camera(self.both(x * 0.5, (x * time["pair"]) / 0.35), side)

        def alert(x):
            return self.camera(self.both(0.5 + x * 0.5, 1, beat=abs(np.sin(min(x * time["alert"] / 0.4, 2) * np.pi))), side)
        return [("1-cards", time["cards"], read, "The camera reads each card's corner"), ("2-add", time["add"], add, f"The app totals {self.total}, the limit"),
                ("3-closed", time["closed"], shut, "Betting is closed"), ("4-count", time["count"], count, "A side camera counts the chips"),
                ("5-hand", time["hand"], hand, said), ("6-pair", time["pair"], pair, "It compares before and after"),
                ("7-alert", time["alert"], alert, "Alert: chip added after betting closed")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", required=True)
    brain = ap.add_mutually_exclusive_group(required=True)
    brain.add_argument("--oracle", action="store_true")
    brain.add_argument("--models")
    ap.add_argument("--stacks", help="with --oracle: read the chips with this stack reader (last.pth)")
    ap.add_argument("--yolox", default=str(HERE.parents[1] / "vendor/YOLOX"))
    ap.add_argument("--hands", choices=["truth", "found"], default="found")
    ap.add_argument("--shape", choices=SHAPES, nargs="+", default=["4x3"])
    ap.add_argument("--out", help="with {shape} in it for several shapes")
    ap.add_argument("--stills", type=Path)
    ap.add_argument("--seen", type=Path, help="a file that keeps the app's answers")
    a = ap.parse_args()
    if a.seen and a.seen.exists():
        answers = pickle.loads(a.seen.read_bytes())
    else:
        models = OracleModels() if a.oracle else TorchModels(a.models, a.yolox)
        if a.stacks:
            models = with_stack_reader(models, a.stacks)
        answers = run(server.Engine(server.Replay(a.replay), models, fast=True, loop=False, find_hands=a.hands == "found"))
        if a.seen:
            a.seen.write_bytes(pickle.dumps(answers))
    for shape in a.shape:
        story = Story(server.Replay(a.replay), answers, shape)
        beats = story.beats()
        print(f"{shape}: {sum(b[1] for b in beats):.1f} s, {story.old} then {story.new} chips, moment {story.late['t_event']:.2f} s")
        if a.stills:
            a.stills.mkdir(parents=True, exist_ok=True)
            for name, _, picture, words in beats:
                for part, x in (("a", 0.1), ("b", 0.62), ("c", 1.0)):
                    story.page(picture(x), words(x) if callable(words) else words).save(a.stills / f"{shape}_{name}{part}.png")
            continue
        out = a.out.format(shape=shape)
        story.film(beats, out)
        print(out)


if __name__ == "__main__":
    main()
