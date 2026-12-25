"""One short clip per cheat, and one of honest moves that raise nothing, in the look of the hero (page.py).

    python scripts/media/cheats.py --round DIR --decks DIR --oracle --shape 4x3 4x5 9x16 --out late_chip_added_{shape}.mp4
    python scripts/media/cheats.py ... --models runs        # with the trained networks
    python scripts/media/cheats.py ... --stills DIR         # the storyboard: a few pictures of each beat, no video

DIR is a round of scripts/tablegen/film.py. The app plays its two videos from the start; every box, count, total and
alert shown is what the app had at that frame. A count that holds for less than 0.4 s is drawn as "not sure" and never
quoted: the ledger waits that long too, so a single misread frame changes nothing. The picture behind them is the same round from the same camera
positions, drawn again closer up, because a film is too coarse to enlarge. Everything is rendered.
"""
import argparse
import json
import multiprocessing
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("app", "table", "tablegen", ""))]
from story import cut, frame, smooth, stack_box, window  # noqa: E402
from page import FPS, SHAPES, Page  # noqa: E402
import film  # noqa: E402
import fine as F  # noqa: E402
import server  # noqa: E402
import tokens as T  # noqa: E402
from observe import OracleModels, TorchModels  # noqa: E402
from picture import RANK_WORDS  # noqa: E402
from record import with_stack_reader  # noqa: E402
from rules import chips_value  # noqa: E402


def watch(folder, models, hands):
    """The app plays the round. Per frame: its boxes, stacks, palms and each spot's cards and total; and its alerts."""
    engine = server.Engine(server.Replay(folder), models, fast=True, loop=False, find_hands=hands == "found")
    seen, detect, observe = [], engine.models.detect, engine.observer.observe
    engine.models.detect = lambda f: seen.append({"boxes": detect(f)}) or seen[-1]["boxes"]

    def keep(frame):
        obs = observe(frame)
        seen[-1].update(stacks=obs["stacks"], hands=obs["hands"])
        return obs
    engine.observer.observe = keep
    for f in engine.source.frames():
        engine.process(f, f.t)
        picture = engine.director.live.picture
        seen[-1]["cards"] = {s["number"]: [c["face"] for c in picture["cards"] if c["spot"] == s["number"]] for s in picture["spots"]}
        seen[-1]["total"] = {s["number"]: s["total"] for s in picture["spots"]}
    return engine.source.views, seen, engine.alerts


class Cheat(Page):
    def __init__(self, shape, folder, decks, run):
        super().__init__(shape, "Rendered", deep=True)
        self.mid = self.clear_foot / 2                  # where the point of interest lies; in 9:16 the picture runs on below
        self.truth = json.loads((Path(folder) / "truth.json").read_text())
        self.views, self.seen, self.alerts = run
        self.kind = self.truth["cheat"]["cheat"] if self.truth["cheat"] else None
        name = self.truth["deck"]
        self.movie = film.Film(self.truth["seed"], self.kind, film.load_deck(Path(decks) / f"{name}.npz"), False, name)
        self.wide = self.shot[0] > 1.2 * self.shot[1]
        self.shots = {}
        if self.kind:
            self.event = self.alerts[0]
            if len(self.alerts) != 1 or self.event["type"] != self.truth["cheat"]["expected_alert"] or self.event["spot"] != self.truth["cheat"]["spot"]:
                raise SystemExit(f"the clip would not be true: planted {self.kind}, raised {[(a['type'], a['spot']) for a in self.alerts]}")
            self.spot, self.detail = self.event["spot"], self.event["detail"]
            self.t0, self.t1 = self.event["t_before"], self.event["t_event"]
        elif self.alerts:
            raise SystemExit(f"an honest round raised {[(a['type'], a['spot']) for a in self.alerts]}")

    # -- the pictures

    def camera_on(self, which, center, across):
        """That camera, looking only at `across` mm of table round a point: (key, camera, its scale, left, top)."""
        cam = self.movie.side_cam if which == "side" else self.movie.over_cam
        p = cam.project([(*center, 0.0 if which != "side" else 8.0 if self.wide or self.tall else 30.0)])[0]
        ppm = cam.f / np.linalg.norm(np.array([*center, 0.0]) - cam.eye)
        k = self.shot[0] / (across * ppm)
        left, top = p[0] * k - self.shot[0] / 2, p[1] * k - self.mid
        return (which, *center, across), cam.scaled(k).window(left, top, *self.shot), k, left, top

    def draw(self, t, which, center, across, near=0.0):
        """(picture, a function from that camera's film pixels to this picture). near = 0 to 1 moves in a little."""
        key, cam, k, left, top = self.camera_on(which, center, across)
        if key not in self.shots:
            self.shots[key] = film.View(cam, self.movie.look, self.movie.deck, self.movie.style, np.random.default_rng(7), which == "side")
        view, i = self.shots[key], self.at(t)
        clean, _ = view.frame(*film.items_at(self.movie.round, i / FPS))
        w, h = self.shot
        win = window((w / 2, self.mid), w * (1 - 0.1 * near), w / h, self.shot)
        z = w / win[2]
        return cut(view.expose(clean, "cheats", i), win, self.shot), lambda x, y: ((x * k - left - win[0]) * z, (y * k - top - win[1]) * z)

    # -- what the app had

    def at(self, t):
        return min(max(round(t * FPS), 0), len(self.seen) - 1)

    def place(self, kind, n=None):
        spot = self.movie.round.layout.spot(n or self.spot)
        circle = getattr(spot, kind)
        return circle.x, circle.y

    def chips(self, t, kind, n=None):
        """(x, y, chips or None) of the stack the app has in that circle now, or None. No chips: it is not sure."""
        x, y = self.place(kind, n)
        near = [s for s in self.seen[self.at(t)]["stacks"] if np.hypot(s["x"] - x, s["y"] - y) < 40]
        return (near[0]["x"], near[0]["y"], near[0]["chips"]) if near else None

    def holds(self, i, kind, n=None):
        """The chips the app counts there in frame i, if that same count lasts for 0.4 s around it; None if not."""
        def count(j):
            found = self.chips(j / FPS, kind, n) if 0 <= j < len(self.seen) else None
            return found and found[2]
        chips, a, b = count(i), i, i
        while chips and b - a < 0.4 * FPS and count(a - 1) == chips:
            a -= 1
        while chips and b - a < 0.4 * FPS and count(b + 1) == chips:
            b += 1
        return chips if chips and b - a + 1 >= 0.4 * FPS else None

    def last_count(self, t, kind, n=None):
        """The last count that held, at t or before."""
        return next(c for i in range(self.at(t), -1, -1) if (c := self.holds(i, kind, n)))

    def mark_chips(self, img, to, t, kind, words, col=F.AZURE, n=None):
        """A box round the chips the app counts there, and what the stack reader said (it reads a larger square, crop_window). words: from dollars to a plate."""
        found = self.chips(t, kind, n)
        if not found:
            return
        x, y, chips = *found[:2], self.holds(self.at(t), kind, n)
        left, top, right, low = stack_box(self.views["side"], x, y, len(chips or []))
        (x0, y0), (x1, y1) = to(left, top), to(right, low)
        frame(ImageDraw.Draw(img), (x0, y0, x1, y1), col if chips else T.LINE, 10 if col == T.ALERT else 6)
        if chips and words:
            self.plate(img, words(chips_value(chips)), 58 if self.wide else 48, (x0 + x1) / 2, min(y1 + 14, self.clear_foot - 150), middle=True)

    def mark_cards(self, img, to, t, col=F.AZURE, face=None):
        """The detector's boxes on this spot's cards, the upper corner of each; `face` only marks that one."""
        zone, best = self.movie.round.layout.spot(self.spot).cards, {}
        for b in self.seen[self.at(t)]["boxes"]:
            x, y = self.views["overhead"].mm(*b.center)
            if b.name != "back" and not b.name.startswith("chip") and zone.x0 <= x <= zone.x1 and zone.y0 <= y <= zone.y1:
                if (face in (None, b.name)) and (b.name not in best or b.y < best[b.name].y):
                    best[b.name] = b
        for b in best.values():
            (x0, y0), (x1, y1) = to(b.x - 1, b.y - 1), to(b.x + b.w + 1, b.y + b.h + 1)
            ImageDraw.Draw(img).rectangle((x0, y0, x1, y1), outline=col, width=10 if col == T.ALERT else 6)

    def sum_of(self, t):
        """The hand as the ledger has it: 9 + 5 = 14."""
        s = self.seen[self.at(t)]
        return " + ".join(f[:-1] for f in s["cards"][self.spot]) + f" = {s['total'][self.spot]}"

    def calm(self, t, step, around):
        """Within 2 s from t on, back or forth: the moment with the hands and sleeves farthest from that point. One on the
        players' side counts as nearer: it stands between the side camera and the chips."""
        def room(i):
            hands = self.truth["frames"][self.at(t + step * i / FPS)]["hands"]
            return min([np.hypot(h["x"] - around[0], h["y"] - around[1]) - h["r"] - 150 * (h["y"] < around[1] - 20) for h in hands] + [160])
        return self.at(t + step * max(range(60), key=room) / FPS) / FPS

    def since(self, t):
        """t, or later: the first moment from which the app can count the bet."""
        while not (self.chips(t, "bet") or [None])[-1] and t < self.t0 - 0.5:
            t += 1 / FPS
        return t

    # -- the stories. A line stays 1.4 to 2.2 s, as in the hero

    def run(self, start, end, picture, words):
        """The round at its real speed from start to end. picture(t, x), words(t)."""
        length = end - start
        return length, lambda x: picture(start + x * length, x), lambda x: words(start + x * length)

    def halves(self, x, make, words):
        """Before and after, side by side; the second slides in and its frame swells twice."""
        (w, h), gap, img = self.shot, 10, Image.new("RGB", self.shot, T.INK)
        size = ((w - gap) // 2, h)
        for late, left in ((False, 0), (True, round(w - size[0] * smooth(0, 1, x / 0.15)))):
            part = make(late, x).crop(((w - size[0]) // 2, 0, (w - size[0]) // 2 + size[0], h))
            self.plate(part, words[late], 62 if self.wide else 52, size[0] / 2, self.clear_foot - (190 if self.wide or self.tall else 210), middle=True)
            img.paste(part, (left, 0))
        return img

    def late(self):
        """A bet that changes after the first card: side camera, then before and after."""
        old, new = (f"${v}" for v in (self.detail["old_value"], self.detail["new_value"]))
        around, wide = self.place("bet"), 200 if self.wide else 165

        def play(t, x):
            img, to = self.draw(t, "side", around, wide, near=x)
            self.mark_chips(img, to, t, "bet", lambda v: f"${v}")           # red waits for the alert
            return self.camera(img, "Side camera")

        def half(late, x):
            t = self.calm(self.t1 + 0.2, 1, around) if late else self.calm(self.t0 - 0.5, -1, around)
            img, to = self.draw(t, "side", around, wide, near=1)
            self.mark_chips(img, to, t, "bet", None, T.ALERT if late else F.AZURE)
            return img
        change = len(self.detail["new"]) - len(self.detail["old"])
        length, picture, words = self.run(self.since(self.t0 - 1.9), self.t1 + 0.7, play, lambda t: f"The app counts this bet: {old}" if t < self.t0 - 0.3
                                          else "Cards are out. Betting is closed")
        return [("1-hand", length, picture, words),
                ("2-alert", 2.2, lambda x: self.camera(self.halves(x, half, (f"Before: {old}", f"After: {new}")), "Side camera"),
                 f"Alert: chip{'s' * (abs(change) != 1)} {'added' if change > 0 else 'taken'} after betting closed")]

    def swap(self):
        """A card that changes under a hand: top camera, then before and after."""
        old, new = (self.detail[k] for k in ("old", "new"))
        around, wide = self.middle(self.t0), 390 if self.shot[0] > 2 * self.shot[1] else 300 if self.wide else 215
        sums = self.sum_of(self.calm(self.t0 - 0.5, -1, around)), self.sum_of(self.event["t_raised"])

        def play(t, x):
            img, to = self.draw(t, "overhead", around, wide, near=x)
            self.mark_cards(img, to, t)
            if t < self.t0:
                self.plate(img, sums[0], 70 if self.wide else 60, self.shot[0] / 2, self.clear_foot - (150 if self.wide or self.tall else 200), middle=True)
            return self.camera(img, "Top camera")

        def half(late, x):
            t = self.calm(self.t1 + 0.2, 1, around) if late else self.calm(self.t0 - 0.5, -1, around)
            img, to = self.draw(t, "overhead", around, max(wide, 260), near=1)
            self.mark_cards(img, to, t, T.ALERT if late else F.AZURE, new if late else old)
            return img
        rank = [RANK_WORDS.get(f[:-1], f[:-1]) for f in (old, new)]
        length, picture, words = self.run(self.t0 - 1.7, self.t1 + 0.5, play, lambda t: "The app adds up the cards" if t < self.t0 - 0.1
                                          else "A hand covers the cards")
        return [("1-hand", length, picture, words),
                ("2-alert", 2.2, lambda x: self.camera(self.halves(x, half, sums), "Top camera"),
                 f"Alert: the {rank[0]} was swapped for {'an' if rank[1] in ('8', 'ace') else 'a'} {rank[1]}")]

    def payout(self):
        """A win that is paid wrong: the bet and the money next to it, from the side."""
        paid, owed = self.detail["paid"], self.detail["expected"][0]
        (x0, y0), (x1, _) = self.place("bet"), self.place("payout")
        around, wide = ((x0 + x1) / 2, y0), 270 if self.wide else 215
        bet = f"${chips_value(self.last_count(self.t0, 'bet'))}"

        def play(t, x):
            img, to = self.draw(t, "side", around, wide, near=x * 0.6)
            self.mark_chips(img, to, t, "bet", lambda v: f"Bet: ${v}")
            self.mark_chips(img, to, t, "payout", lambda v: f"Paid: ${v}")
            return self.camera(img, "Side camera")
        end = self.calm(self.t1 + 0.4, 1, around)

        def alert(x):
            img, to = self.draw(end, "side", around, wide, near=0.6 + 0.4 * x)
            self.mark_chips(img, to, end, "bet", lambda v: f"Bet: ${v}")
            self.mark_chips(img, to, end, "payout", lambda v: f"Paid: ${v}", T.ALERT)
            return self.camera(img, "Side camera")
        start = self.t0 - 2.1
        length, picture, words = self.run(start, self.t1 + 0.7, play, lambda t: f"This {bet} bet won. Pay ${owed}" if t < self.t0 - 0.4 else "The dealer pays")
        return [("1-hand", length, picture, words), ("2-alert", 2.2, alert, f"Alert: paid ${paid}, not ${owed}")]

    def loss(self):
        """A lost bet that stays on the table after the cards are gone: from above."""
        x, y = self.middle(self.t0)
        low = self.place("bet")[1] - 48                      # the frame holds the bet circle and the cards
        around, wide = (x, (y + 60 + low) / 2), (y + 60 - low) * self.shot[0] / self.clear_foot
        total = self.seen[self.at(self.t0)]["total"][self.spot]

        def money(img, to, t, col, words):
            x, y = self.views["overhead"].px(*self.chips(t, "bet")[:2]) if self.chips(t, "bet") else (None, None)
            if x is None:
                return
            r = 24 * np.hypot(*np.subtract(self.views["overhead"].px(1, 0), self.views["overhead"].px(0, 0)))
            (x0, y0), (x1, y1) = to(x - r, y - r), to(x + r, y + r)
            ImageDraw.Draw(img).rectangle((x0, y0, x1, y1), outline=col, width=10 if col == T.ALERT else 6)
            self.plate(img, words.format(chips_value(self.last_count(t, "bet"))), 52 if self.wide else 46, x1 + 14, (y0 + y1) / 2 - 36)

        def play(t, x):
            img, to = self.draw(t, "overhead", around, wide, near=x * 0.5)
            if t < self.t0:
                self.mark_cards(img, to, t)
                self.plate(img, self.sum_of(t), 62 if self.wide else 54, self.shot[0] / 2, self.clear_foot * 0.5, middle=True)
            money(img, to, t, F.AZURE, "Bet: ${}")
            return self.camera(img, "Top camera")
        end = self.calm(self.t1 + 0.4, 1, around)

        def alert(x):
            img, to = self.draw(end, "overhead", self.place("bet"), 260, near=x)
            money(img, to, end, T.ALERT, "Still here: ${}")
            return self.camera(img, "Top camera")
        length, picture, words = self.run(self.t0 - 1.9, self.t1 + 0.9, play, lambda t: f"{total} is over 21: it loses" if t < self.t0 - 0.1
                                          else "The dealer takes the cards")
        return [("1-hand", length, picture, words), ("2-alert", 2.2, alert, "Alert: lost bet not collected")]

    def middle(self, t):
        """The middle of this spot's cards on the table, mm."""
        cards = [c for c, _ in film.items_at(self.movie.round, t)[0] if c.zone == self.spot]
        return float(np.mean([c.x for c in cards])), float(np.mean([c.y for c in cards]))

    def honest(self, move):
        """A move that changes nothing: a bet that is nudged, or a hand that rests on one. Nothing is raised."""
        m = next(m for m in self.movie.round.moves if m.who != "dealer" and m.visit.act.__name__ == {"nudge": "nudge", "rest": "<lambda>"}[move]
                 and self.movie.round.layout.zone_of(*m.target, "stack"))
        n, wide = m.spot.number, 200 if self.wide else 165
        around, start, end = self.place("bet", n), max(m.arrive - 1.0, m.leave - 2.6), m.leave + 2.2
        after = [self.chips(m.leave + 0.3 + i / FPS, "bet", n) for i in range(57)]
        if not all(c and c[2] for c in after):
            raise SystemExit("the bet can't be counted right after this move: take another round")
        bet = f"${chips_value(self.last_count(m.arrive, 'bet', n))}"

        def play(t, x):
            img, to = self.draw(t, "side", around, wide, near=x)
            found = self.chips(t, "bet", n)
            if found and self.holds(self.at(t), "bet", n):
                self.mark_chips(img, to, t, "bet", lambda v: f"${v}", T.OK if t > m.leave + 0.2 else F.AZURE, n)
            else:
                self.plate(img, f"Hidden. Last count: {bet}", 50 if self.wide else 44, self.shot[0] / 2, self.clear_foot - (150 if self.wide or self.tall else 260), middle=True)
            return self.camera(img, "Side camera")
        lines = {"nudge": ("A player nudges the bet", f"Still {bet}, so no alert"), "rest": ("A hand hides the bet", f"Still {bet}, so no alert")}[move]
        return [("1-hand", *self.run(start, end, play, lambda t: lines[t > m.leave + 0.2]))]

    def beats(self, move):
        if not self.kind:
            return self.honest(move)
        return {"late_chip_added": self.late, "late_chip_removed": self.late, "card_swap": self.swap, "overpay": self.payout,
                "underpay": self.payout, "loss_not_collected": self.loss}[self.kind]()


def one(shape, a, run):
    clip = Cheat(shape, a.round, a.decks, run)
    beats = clip.beats(a.move)
    print(f"{shape}: {sum(b[1] for b in beats):.1f} s", flush=True)
    if not a.stills:
        clip.film(beats, a.out.format(shape=shape))
        return
    a.stills.mkdir(parents=True, exist_ok=True)
    for name, _, picture, words in beats:
        for part, x in (("a", 0.05), ("b", 0.55), ("c", 1.0)):
            clip.page(picture(x), words(x) if callable(words) else words).save(a.stills / f"{Path(a.out or a.round).stem.replace('_{shape}', '')}_{shape}_{name}{part}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--round", required=True)
    ap.add_argument("--decks", required=True, help="the decks the round was filmed with")
    brain = ap.add_mutually_exclusive_group(required=True)
    brain.add_argument("--oracle", action="store_true")
    brain.add_argument("--models")
    ap.add_argument("--stacks", help="with --oracle: read the chips with this stack reader (last.pth)")
    ap.add_argument("--yolox", default=str(HERE.parents[1] / "vendor/YOLOX"))
    ap.add_argument("--hands", choices=["truth", "found"], default="found")
    ap.add_argument("--shape", choices=SHAPES, nargs="+", default=["4x3"])
    ap.add_argument("--out", help="with {shape} in it for several shapes")
    ap.add_argument("--stills", type=Path)
    ap.add_argument("--move", choices=["nudge", "rest"], default="nudge", help="an honest round: which of its odd moves to show")
    ap.add_argument("--seen", type=Path, help="keep what the app saw in this file, and use it when it is there")
    a = ap.parse_args()
    if a.seen and a.seen.is_file():
        run = pickle.loads(a.seen.read_bytes())
    else:
        models = OracleModels() if a.oracle else TorchModels(a.models, a.yolox)
        if a.stacks:
            models = with_stack_reader(models, a.stacks)
        run = watch(a.round, models, a.hands)           # once; every shape shows the same run
        if a.seen:
            a.seen.write_bytes(pickle.dumps(run))
    for e in run[2]:
        print(f"alert: {e['type']} at spot {e['spot']}, {e['t_event']:.2f} s, raised {e['t_raised']:.2f} s", flush=True)
    if len(a.shape) == 1:
        return one(a.shape[0], a, run)
    jobs = [multiprocessing.get_context("spawn").Process(target=one, args=(shape, a, run)) for shape in a.shape]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    if any(job.exitcode for job in jobs):
        raise SystemExit("a shape failed")


if __name__ == "__main__":
    main()
