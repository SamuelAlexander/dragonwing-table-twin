"""The fullest tables the rules allow, to test the limit of boxes a frame on the board (scripts/board/imsdk_source.py).

    python scripts/tablegen/full_table.py --decks DIR --out DIR --n 50

Three groups of n pictures, every corner in sight, cards and stacks inside the zones of scripts/table/layout.py:
  two    26 cards with two printed corners, 6 stacks:                              58 boxes
  four   the same with a deck that prints four corners:                           110 boxes
  spare  the same and a loose chip on the middle of every card, more than allowed: 136 boxes
Where 26 comes from: one deck, three spots, no splits. A player draws below 21 and the dealer below 17, so before their
last cards the four hands hold at most 3 x 20 + 16 = 76 points. The 23 cheapest cards of a deck hold 78, so at most 22 cards
fit, and one last card each makes 26. Such a deal exists: `DEAL`.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "table")]
import compose as C  # noqa: E402
import decks as D  # noqa: E402
import render as R  # noqa: E402
from layout import Layout  # noqa: E402

DEAL = {"dealer": "2 2 2 2 3 A A A A 8", 1: "3 3 3 4 6 7", 2: "4 4 4 8 10", 3: "5 5 5 5 8"}      # in the order dealt
GROUPS = {"two": 58, "four": 110, "spare": 136}


def four_corners(deck):
    """The deck with its corner index printed in all four corners."""
    faces = deck["faces"].copy()
    for face, (x0, y0, x1, y1) in zip(faces, np.asarray(deck["boxes"]) * D.PX):
        x0, y0, x1, y1 = int(x0) - 2, int(y0) - 2, int(np.ceil(x1)) + 2, int(np.ceil(y1)) + 2
        patch = face[y0:y1, x0:x1].copy()
        face[y0:y1, D.W - x1:D.W - x0] = patch
        face[D.H - y1:D.H - y0, x0:x1] = patch[::-1, ::-1]
    return {**deck, "faces": faces, "four": True}


def picture(seed, folder, group, ppm=2.13, ss=1.5):
    rng = np.random.default_rng(seed)
    deck = C.load_deck(folder, "test", rng)
    if group != "two" and not deck["four"]:
        deck = four_corners(deck)
    layout, cards, left = Layout(), [], {r: list(rng.permutation(4)) for r in set(" ".join(DEAL.values()).split())}
    for who, deal in DEAL.items():
        ranks = deal.split()
        for i, r in enumerate(ranks):
            face = D.CARDS.index(r + "DHSC"[left[r].pop()])
            if who == "dealer":
                x, y = (i - (len(ranks) - 1) / 2) * 64.5, 180.0
            else:
                box = layout.spot(who).cards
                x, y = box.x0 + 50 + 95 * (i % 3), box.y0 + 60 + 125 * (i // 3)
            cards.append(R.Card(x + rng.normal(0, 0.3), y + rng.normal(0, 1.5), rng.normal(0, 0.008), face))
    places = [(c.x, c.y) for s in layout.spots for c in (s.bet, s.payout)] + ([(c.x, c.y) for c in cards] if group == "spare" else [])
    stacks = [R.Stack(x, y, [R.COLORS[k] for k in rng.integers(0, 3, int(rng.integers(1, 6)) if i < 6 else 1)])
              for i, (x, y) in enumerate(places)]
    sc = R.Scene(R.overhead(1920 / ppm, rng.uniform(600, 850)), rng, deck, R.ChipStyle(rng, held_out=True), ss)
    sc.felt(C.felt_color(rng), [], lines=(200, 200, 200))
    C.draw_world(sc, rng, cards, stacks, [])
    return C.shoot(sc, rng), C.labels(sc, cards, stacks, deck["boxes"], (1920, 1080), ss, bool(deck["four"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=970000)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for g, group in enumerate(GROUPS):
        for i in range(a.n):
            img, lab = picture(a.seed + 1000 * g + i, a.decks, group)
            name = f"{g * a.n + i:04d}.png"
            cv2.imwrite(str(out / "images" / name), img)
            rows.append({"file": name, "group": group, "boxes": [[C.CLASSES[q[0]], *map(float, q[1:5])] for q in lab]})
        print(group, "boxes a picture:", sorted({len(r["boxes"]) for r in rows if r["group"] == group}), flush=True)
    (out / "truth.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
