"""The launch video, joined from the finished clips, with a results card and an end card. Silent; every word is on the picture.

    python scripts/media/launch.py --shape 16x9 4x5 9x16 --clips "DIR/{shape}/{name}.mp4" --out media/video/launch_{shape}.mp4
    python scripts/media/launch.py --shape 16x9 --stills DIR         # the two cards only

The clips and the cards are encoded alike (page.py), so they are joined without encoding them again.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import ImageDraw

from page import SHAPES, T, Page, typo

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ["hero", "stages", "swap", "overpay", "rest"]
SEED = 7


class Card(Page):
    """A full picture on the brand's ground, without the band."""

    def __init__(self, shape, ground):
        super().__init__(shape, "")
        self.wide = shape == "16x9"
        self.base = T.ground(self.size, ground, seed=SEED).convert("RGB")
        self.x = 144 if self.wide else 60 if self.tall else 70

    def page(self, picture, words):
        return self.bug_on(picture)

    def line(self, d, y, words, weight, size, color):
        room = self.size[0] - self.x - (140 if self.tall else self.x)
        assert typo.width(words, weight, size) <= room, f"too long: {words}"
        typo.put(d, (self.x, y), words, weight, size, color)


class Score(Card):
    """A dot per rendered cheat, filled when the app caught it, then the honest rounds."""

    def __init__(self, shape):
        super().__init__(shape, "low")
        self.n = json.loads((ROOT / "results/gates2/rounds_by_deck.json").read_text())["all_60"]

    def draw(self, x):
        n, img, t = self.n, self.base.copy(), x * 4.6
        d, k = ImageDraw.Draw(img), 1 if self.wide else 0.82
        y = 290 if self.wide else 640 if self.tall else 380
        self.line(d, y, f"{n['caught']} of {n['cheats']}", "ExtraBold", round(200 * k), T.ACCENT)
        self.line(d, y + 88 * k, "cheats caught", "ExtraBold", round(72 * k), T.TEXT)
        step, r = (92, 32) if self.wide else (84, 30)
        top = y + 200 * k
        for i in range(n["cheats"]):
            grow = min(max((t - 0.3 - i * 0.045) / 0.18, 0), 1)
            cx, cy, q = self.x + r + i % 10 * step, top + i // 10 * step, r * grow
            if grow:
                d.ellipse((cx - q, cy - q, cx + q, cy + q), fill=T.ACCENT if i < n["caught"] else None,
                          outline=None if i < n["caught"] else T.TEXT_2, width=5)
        if t > 1.9:
            self.line(d, top + 3 * step + 70 * k, f"{n['false_alerts']} false alerts in {n['honest']} honest rounds", "ExtraBold", 72 if self.wide else 46, T.TEXT)
        small = ["Rendered rounds, scored on a computer. Never tried on a real table."] if self.wide else ["Rendered rounds, scored on a computer.", "Never tried on a real table."]
        for i, words in enumerate(small):
            self.line(d, top + 3 * step + 140 * k + i * 48, words, "SemiBold", 42 if self.wide else 36, T.TEXT_2)
        return img


class End(Card):
    def __init__(self, shape):
        super().__init__(shape, "tall" if SHAPES[shape][0][1] > SHAPES[shape][0][0] else "lap")
        runs = json.loads((ROOT / "results/board/speed_trained.json").read_text())
        self.speed = round(min(runs[c]["mean_fps"] for c in ("late-chip", "swapped-card")))       # the slower of the two clips

    def draw(self, x):
        img = self.base.copy()
        d, big = ImageDraw.Draw(img), 120 if self.wide else 88
        y = 400 if self.wide else 700 if self.tall else 480
        for words in ("It flags chips,", "never people."):
            self.line(d, y, words, "ExtraBold", big, T.TEXT)
            y += round(big * 1.12)
        y += 10
        for words in ([f"Runs on the Dragonwing IQ-9075 at {self.speed} frames/s"] if self.wide else ["Runs on the Dragonwing IQ-9075", f"at {self.speed} frames/s"]):
            self.line(d, y, words, "SemiBold", 46, T.TEXT_2)
            y += 62
        y += 50
        for words in (["github.com/SamuelAlexander/dragonwing-table-twin"] if self.wide else ["github.com/SamuelAlexander/", "dragonwing-table-twin"]):
            self.line(d, y, words, "Bold", 52, T.ACCENT)
            y += 64
        self.line(d, y + 6, "Guide, code and models", "SemiBold", 42, T.TEXT_2)
        self.line(d, y + 96, "Footage: AI-generated until 0:23, then rendered", "SemiBold", 36 if self.wide else 34, T.TEXT_2)
        return img


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shape", choices=SHAPES, nargs="+", required=True)
    ap.add_argument("--clips", help="with {shape} and {name} in it")
    ap.add_argument("--out", help="with {shape} in it")
    ap.add_argument("--stills", type=Path)
    a = ap.parse_args()
    for shape in a.shape:
        score, end = Score(shape), End(shape)
        if a.stills:
            score.page(score.draw(1), "").save(a.stills / f"score_{shape}.png")
            end.page(end.draw(1), "").save(a.stills / f"end_{shape}.png")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            score.film([("score", 4.6, score.draw, "")], f"{tmp}/score.mp4")
            end.film([("end", 4.6, end.draw, "")], f"{tmp}/end.mp4")
            names = [Path(a.clips.format(shape=shape, name=n)).resolve() for n in CLIPS] + [f"{tmp}/score.mp4", f"{tmp}/end.mp4"]
            Path(tmp, "list").write_text("".join(f"file '{n}'\n" for n in names))
            out = a.out.format(shape=shape)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", f"{tmp}/list", "-c", "copy", "-movflags", "+faststart", out], check=True)
            print(out)


if __name__ == "__main__":
    main()
