"""Random blackjack tables with exact labels, for training and for the gate tests.

    detector tiles (COCO layout, 56 classes: 52 corner indices, card back, three chip colors)
        python scripts/tablegen/compose.py tiles --decks DIR --out DIR --n 2000 --split train
    whole-table previews with their labels drawn
        python scripts/tablegen/compose.py preview --decks DIR --out DIR --n 2
    stack crops for the side camera (npz: images, labels [n, 5] with 0 empty 1 red 2 green 3 black)
        python scripts/tablegen/compose.py stacks --decks DIR --out FILE.npz --n 4000 --split train
Split `train` uses the training decks; `test` uses every other deck of the folder and chip styles
that training never sees.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

try:
    from . import decks as D, render as R
except ImportError:
    import decks as D
    import render as R

CLASSES = D.CARDS + ["back", "chip_red", "chip_green", "chip_black"]
BACK, CHIP0 = 52, 53
FELTS = [(60, 95, 25), (50, 80, 20), (75, 110, 40), (110, 60, 25), (90, 45, 20), (45, 30, 110), (70, 70, 70),
         (40, 60, 30), (120, 140, 160), (60, 80, 110)]
SKINS = [(110, 140, 200), (90, 120, 175), (70, 95, 145), (50, 70, 110), (130, 165, 215), (40, 55, 85)]
VIS_MIN = 0.75               # a corner counts in the tests from this visible share up
MAX_AREA = 6.0                # a training view covers at most this many whole tables ...
MIN_DOWN = np.sin(np.radians(10))        # ... and looks at least 10 degrees below the horizon
VIS_TRAIN = 0.6              # training also learns the ones a little below it


def load_deck(folder, split, rng):
    names = sorted(q for q in Path(folder).glob("*_[0-9]*.npz") if q.stem.startswith("train_") == (split == "train"))
    z = np.load(names[rng.integers(len(names))])
    return {k: z[k] for k in ("faces", "boxes", "back", "alpha", "four")}


def felt_color(rng):
    c = np.array(FELTS[rng.choice(len(FELTS), p=[.2, .2, .15, .1, .08, .06, .06, .07, .04, .04])], float)
    return np.clip(c * rng.uniform(0.7, 1.35) + rng.uniform(-10, 10, 3), 5, 235)


def place_hands(rng, area, n_hands, faces, tight=0.0):
    """Card groups the way they lie on a table: fanned, sometimes one card, sometimes loose."""
    w, h = area
    out = []
    for _ in range(n_hands):
        if not faces:
            break
        x, y = rng.uniform(-w / 2, w / 2), rng.uniform(-h / 2, h / 2)
        rot = rng.normal(0, 0.12) + rng.choice([0, 0, np.pi, np.pi / 2, -np.pi / 2]) if rng.random() < 0.6 \
            else rng.uniform(0, 2 * np.pi)
        step = np.array([rng.uniform(12, 70), rng.uniform(-30, 4)])
        if tight and rng.random() < tight:               # the next card covers part of this one's corner
            step = np.array([rng.uniform(5, 14), rng.uniform(-14, 4)])
        c, s = np.cos(rot), np.sin(rot)
        for i in range(min(len(faces), int(rng.choice([1, 2, 2, 3, 4])))):
            off = step * i + rng.normal(0, 1.5, 2)
            px, py = x + off[0] * c - off[1] * s, y + off[0] * s + off[1] * c
            face = -1 if rng.random() < 0.10 else faces.pop()
            out.append(R.Card(px, py, rot + rng.normal(0, 0.05), face))
    return out


def random_hand(rng, x, y):
    pose = [(rng.uniform(45, 88), rng.normal((i - 1.5) * 0.12, 0.10)) for i in range(4)]
    pose.append((rng.uniform(45, 65), rng.uniform(0.35, 1.0)))
    skin = np.clip(np.array(SKINS[rng.integers(len(SKINS))], float) * rng.uniform(0.85, 1.15), 0, 255)
    return R.Hand(x, y, rng.uniform(0, 2 * np.pi), rng.uniform(0.85, 1.1), tuple(skin),
                  tuple(rng.uniform(10, 220, 3)), tuple(pose), rng.uniform(8, 60))


def clutter(sc, rng):
    """Loud backgrounds: bars, blobs and outlines, so a card is never just 'the bright thing'."""
    h, w = sc.img.shape[:2]
    for _ in range(int(rng.integers(3, 40))):
        col = rng.uniform(5, 245, 3).tolist()
        p, q = rng.uniform(0, 1, (2, 2)) * (w, h)
        kind = rng.integers(3)
        if kind == 0:
            cv2.line(sc.img, tuple(map(int, p)), tuple(map(int, q)), col, int(rng.integers(1, 40)), cv2.LINE_AA)
        elif kind == 1:
            cv2.ellipse(sc.img, tuple(map(int, p)), tuple(map(int, rng.uniform(5, 160, 2))),
                        rng.uniform(0, 180), 0, 360, col, int(rng.choice([-1, 2, 5])), cv2.LINE_AA)
        else:
            c = cv2.boxPoints((tuple(map(float, p)), tuple(map(float, rng.uniform(8, 260, 2))), rng.uniform(0, 90)))
            cv2.polylines(sc.img, [c.astype(np.int32)], True, col, int(rng.integers(1, 8)), cv2.LINE_AA)


def draw_world(sc, rng, cards, stacks, hands):
    uid = 1
    for c in cards:
        c.uid = uid
        uid += 1
        sc.card(c)
    for s in sorted(stacks, key=lambda s: -np.hypot(s.x - sc.cam.eye[0], s.y - sc.cam.eye[1])):
        s.uid = uid
        uid += 1
        sc.stack(s)
    for hd in hands:
        hd.uid = uid
        uid += 1
        sc.hand(hd)


def labels(sc, cards, stacks, boxes, size, ss, four=False, vis_min=VIS_MIN):
    out = []
    w, h = size

    def add(cls, pts, vis):
        x0, y0 = pts.min(0) / ss
        x1, y1 = pts.max(0) / ss
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if cx1 - cx0 < 3 or cy1 - cy0 < 3 or (cx1 - cx0) * (cy1 - cy0) < 0.6 * (x1 - x0) * (y1 - y0):
            return
        out.append((cls, cx0, cy0, cx1 - cx0, cy1 - cy0, vis))

    for c in cards:
        if c.face < 0:
            v = sc.visible(c.corners(), c.uid)
            if v >= 0.35:
                add(BACK, sc.cam.project(c.corners()), v)
            continue
        x0, y0, x1, y1 = boxes[c.face]
        rx0, rx1, by0, by1 = D.CARD_W - x1, D.CARD_W - x0, D.CARD_H - y1, D.CARD_H - y0
        spots = [(x0, y0, x1, y1), (rx0, by0, rx1, by1)]
        if four:
            spots += [(rx0, y0, rx1, y1), (x0, by0, x1, by1)]
        for q in spots:
            quad = c.corners(*q)
            v = sc.visible(quad, c.uid)
            if v >= vis_min:
                add(c.face, sc.cam.project(quad), v)
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    for s in stacks:
        ring = np.stack([s.x + R.CHIP_R * np.cos(t), s.y + R.CHIP_R * np.sin(t)], 1)
        top = np.column_stack([ring, np.full(32, len(s.chips) * R.CHIP_H)])
        v = sc.visible(top, s.uid)
        if v >= 0.35:
            pts = np.concatenate([sc.cam.project(top), sc.cam.project(np.column_stack([ring, 0 * t]))])
            add(CHIP0 + R.COLORS.index(s.chips[-1]), pts, v)
    return out


def shoot_hard(sc, rng):
    """For training: more motion blur than the tests have, and sometimes too much light."""
    motion = (int(rng.integers(3, 7)), rng.uniform(0, np.pi)) if rng.random() < 0.2 else None
    if rng.random() < 0.15:
        sc.warm = sc.warm * rng.uniform(1.15, 1.6)
    return sc.shoot(blur=rng.uniform(0.3, 1.1), noise=rng.uniform(1, 8), quality=int(rng.integers(60, 97)), motion=motion)


def shoot(sc, rng, soft=1.0):
    motion = (int(rng.integers(3, 6)), rng.uniform(0, np.pi)) if rng.random() < 0.08 * soft else None
    return sc.shoot(blur=rng.uniform(0.3, 1.0) * (soft ** 0.5), noise=rng.uniform(1, 8),
                    quality=int(rng.integers(60, 97)), motion=motion)


def table(seed, split, decks, window=None, px_per_mm=None, ss=1.5):
    """One overhead view. window=(w, h): a random window of that many pixels, else the whole frame."""
    rng = np.random.default_rng(seed)
    deck = load_deck(decks, split, rng)
    style = R.ChipStyle(rng, held_out=split != "train")
    ppm = px_per_mm or rng.uniform(1.4, 2.9)
    height = rng.uniform(550, 850)
    train = split == "train"
    slant = (0, 0)
    if train and rng.random() < 0.3:                     # a phone or a camera at the table's side, up to 50 degrees
        a, r = rng.uniform(0, 2 * np.pi), height * np.tan(np.radians(rng.uniform(15, 50)))
        slant = (r * np.cos(a), r * np.sin(a))
    tilt = slant if any(slant) else rng.uniform(-1, 1, 2) * (60 if rng.random() < 0.7 or split != "train" else 380)
    roll = rng.normal(0, 0.03)
    full = (1920, 1080)
    size = window or full
    x0, y0 = (rng.uniform(0, full[0] - window[0]), rng.uniform(0, full[1] - window[1])) if window else (0, 0)
    while True:
        cam = R.overhead(1920 / ppm, height, tilt=tilt, roll=roll)
        if window:
            cam = cam.window(x0, y0, *window)
        # the table area this view covers, so objects land inside it
        corners, down = [], []
        for u, v in ((0, 0), (size[0], 0), (size[0], size[1]), (0, size[1])):
            d = cam.R.T @ np.array([(u - cam.c[0]) / cam.f, (v - cam.c[1]) / cam.f, 1.0])
            corners.append(cam.eye + d * (-cam.eye[2] / d[2]))
            down.append(-d[2] / np.linalg.norm(d))
        corners = np.array(corners)[:, :2]
        mid, span = corners.mean(0), corners.max(0) - corners.min(0)
        area = span[0] * span[1] / (900 * 506)
        if not train or (area <= MAX_AREA and min(down) >= MIN_DOWN):
            break
        tilt = 0.9 * np.asarray(tilt)                    # it looks towards the horizon: thousands of stacks; look down more
    sc = R.Scene(cam, rng, deck, style, ss)
    spots = [(mid[0] + rng.uniform(-.5, .5) * span[0], mid[1] + rng.uniform(-.5, .5) * span[1], rng.uniform(28, 48))
             for _ in range(int(rng.integers(0, 4)))]
    sc.felt(felt_color(rng), spots, lines=tuple(rng.uniform(150, 250) * np.array([rng.uniform(.7, 1), 1, 1])))
    if split == "train" and rng.random() < 0.25:         # not every table is plain felt
        clutter(sc, rng)
    faces = rng.permutation(52).tolist()
    cards = place_hands(rng, span * 0.95, max(1, rng.poisson(1.2 + 5 * area)), faces, 0.3 if train else 0.0)
    for c in cards:
        c.x += mid[0]
        c.y += mid[1]
    stacks = []
    for _ in range(rng.poisson(0.7 + 6 * area)):
        p = mid + rng.uniform(-.5, .5, 2) * span
        if train and cards and rng.random() < 0.15:      # a chip that lies partly on a card's corner
            c = cards[rng.integers(len(cards))]
            p = c.corners()[rng.choice([0, 2]), :2] + rng.normal(0, 14, 2)
        near = [np.hypot(p[0] - s.x, p[1] - s.y) for s in stacks]
        if near and min(near) < 41:
            continue
        n = int(rng.integers(1, 6))
        col = [R.COLORS[rng.integers(3)]] * n if rng.random() < 0.6 else [R.COLORS[i] for i in rng.integers(0, 3, n)]
        stacks.append(R.Stack(p[0], p[1], col))
    hands = [random_hand(rng, *(mid + rng.uniform(-.55, .55, 2) * span)) for _ in range(rng.poisson(0.5))]
    draw_world(sc, rng, cards, stacks, hands)
    lab = labels(sc, cards, stacks, deck["boxes"], size, ss, bool(deck["four"]), VIS_TRAIN if train else VIS_MIN)
    return (shoot_hard if train else shoot)(sc, rng), lab


def side_camera(rng, elev_deg, ppm, target):
    dist = rng.uniform(350, 750)
    az = rng.uniform(0, 2 * np.pi)
    e = np.radians(elev_deg)
    eye = np.array(target) + dist * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)])
    return R.Camera(eye, target, ppm * dist, (256, 256), up=(0, 0, 1), roll=rng.normal(0, 0.02))


STACK_IN = 96            # stack crop, pixels
STACK_MM = 62.0          # width of table the crop shows


def stack_crop(seed, split, decks, elev=None, ppm=None, n_chips=None, ss=2.0):
    """A stack as the side camera sees it, cropped where the overhead camera says it stands."""
    rng = np.random.default_rng(seed)
    style = R.ChipStyle(rng, held_out=split != "train")
    elev = rng.uniform(4, 40) if elev is None else elev
    ppm = rng.uniform(1.3, 3.2) if ppm is None else ppm
    n = int(rng.integers(0, 6)) if n_chips is None else n_chips
    chips = [R.COLORS[rng.integers(3)]] * n if rng.random() < 0.4 else [R.COLORS[i] for i in rng.integers(0, 3, n)]
    cam = side_camera(rng, elev, ppm, (0, 0, 5 * R.CHIP_H / 2))
    side = STACK_MM * ppm
    err = rng.normal(0, 1.5, 2) * ppm                    # the overhead position is a little off
    k = int(round(side))
    cam = cam.window(128 - side / 2 + err[0], 128 - side / 2 + err[1], k, k)
    sc = R.Scene(cam, rng, None, style, ss)
    sc.felt(felt_color(rng), [(rng.normal(0, 6), rng.normal(0, 6), rng.uniform(28, 48))] if rng.random() < .7 else [])
    stacks = [R.Stack(0, 0, chips)] if n else []
    view = np.array([cam.eye[0], cam.eye[1]]) / np.hypot(cam.eye[0], cam.eye[1])
    for _ in range(rng.poisson(0.6)):                    # neighbors beside or behind, never in front
        a = rng.uniform(np.pi / 2.4, 2 * np.pi - np.pi / 2.4)
        d = rng.uniform(44, 110)
        v = np.array([view[0] * np.cos(a) - view[1] * np.sin(a), view[0] * np.sin(a) + view[1] * np.cos(a)]) * d
        if all(np.hypot(v[0] - s.x, v[1] - s.y) > 42 for s in stacks):
            stacks.append(R.Stack(v[0], v[1], [R.COLORS[i] for i in rng.integers(0, 3, int(rng.integers(1, 6)))]))
    draw_world(sc, rng, [], stacks, [])
    img = cv2.resize(shoot(sc, rng, 0.6), (STACK_IN, STACK_IN), interpolation=cv2.INTER_LINEAR)
    lab = np.zeros(5, np.uint8)
    lab[:n] = [1 + R.COLORS.index(c) for c in chips]
    return img, lab, elev, ppm


# writers -------------------------------------------------------------------------------------
def _tile_job(a):
    cv2.setNumThreads(1)
    seed, split, decks, out, win, ppm = a
    img, lab = table(seed, split, decks, window=win, px_per_mm=ppm)
    name = f"{split}_{seed}.jpg"
    cv2.imwrite(str(Path(out) / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return name, img.shape[1], img.shape[0], lab


def _stack_job(a):
    cv2.setNumThreads(1)
    return [stack_crop(*x) for x in a]


def draw_labels(img, lab):
    img = img.copy()
    for cls, x, y, w, h, _ in lab:
        col = (255, 200, 0) if cls < 52 else (200, 120, 255) if cls == BACK else (0, 220, 255)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col, 1)
        cv2.putText(img, CLASSES[cls].replace("chip_", ""), (int(x), int(y) - 3), 0, 0.45, col, 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tiles", "preview", "stacks"])
    ap.add_argument("--decks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--win", type=int, nargs=2, default=(640, 640))
    ap.add_argument("--full", action="store_true", help="tiles: the whole 1920x1080 view")
    ap.add_argument("--ppm", type=float, default=None, help="fix the scale, pixels per mm")
    ap.add_argument("--elev", type=float, default=None, help="stacks: fix the view angle above the table")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    base = a.seed + (10_000_000 if a.split == "test" else 0)
    if a.what == "stacks":
        jobs = [(base + i, a.split, a.decks, a.elev, a.ppm) for i in range(a.n)]
        chunks = [jobs[i:i + 50] for i in range(0, a.n, 50)]
        with ProcessPoolExecutor(a.jobs) as ex:
            r = [x for c in ex.map(_stack_job, chunks) for x in c]
        np.savez(a.out, images=np.stack([x[0] for x in r]), labels=np.stack([x[1] for x in r]),
                 elev=np.array([x[2] for x in r], np.float32), ppm=np.array([x[3] for x in r], np.float32))
        print(a.out, len(r))
        return
    out = Path(a.out)
    if a.what == "preview":
        out.mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            img, lab = table(base + i, a.split, a.decks, px_per_mm=a.ppm or 2.13)
            cv2.imwrite(str(out / f"{a.split}_{i}.jpg"), img)
            cv2.imwrite(str(out / f"{a.split}_{i}_labels.jpg"), draw_labels(img, lab))
            print(i, len(lab))
        return
    (out / "images").mkdir(parents=True, exist_ok=True)
    win = None if a.full else tuple(a.win)
    jobs = [(base + i, a.split, a.decks, a.out, win, a.ppm) for i in range(a.n)]
    images, anns = [], []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (name, w, h, lab) in enumerate(ex.map(_tile_job, jobs, chunksize=16)):
            images.append({"id": i, "file_name": name, "width": w, "height": h})
            for cls, x, y, bw, bh, v in lab:
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cls + 1, "iscrowd": 0,
                             "bbox": [round(float(q), 2) for q in (x, y, bw, bh)], "area": float(bw * bh),
                             "visible": round(v, 3)})
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    (out / f"{a.split}.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    print(out, len(images), "images", len(anns), "boxes")


if __name__ == "__main__":
    main()
