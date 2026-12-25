"""Card decks as textures, with the exact place of every corner index.

A deck is 52 faces at PX pixels per mm plus one back. Training decks are drawn here: random
open-license fonts, suit shapes, index sizes, margins, inks and card stock. Test decks never lend
their letters to training: two public-domain decks, Byron Knoll's
(github.com/notpeter/Vector-Playing-Cards) and Saul Spatz's (github.com/saulspatz/SVGCards), and the
decks of `--kind dev` and `--kind test`, drawn here with the fonts that fonts.py keeps apart.
`--kind test` also takes a third published deck (github.com/masa-ottii/PlayingCardsSVG, CC0), its
letters set in a test font, as test_100.
Court pictures come from Knoll's deck; the training decks cover its corners with their own index.

    python scripts/tablegen/decks.py --art art --out <dir> --train 160
"""
import argparse
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PX = 5.0                      # texture pixels per mm
CARD_W, CARD_H = 63.0, 88.0   # poker size, mm
W, H = int(CARD_W * PX), int(CARD_H * PX)
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["S", "H", "D", "C"]
CARDS = [r + s for s in SUITS for r in RANKS]     # class id = index in this list

# pips of 2 to 10: column 0, 1 or 2, and the height as a fraction of the card
_PIPS = {
    2: [(1, .2), (1, .8)], 3: [(1, .2), (1, .5), (1, .8)],
    4: [(0, .2), (2, .2), (0, .8), (2, .8)],
    5: [(0, .2), (2, .2), (1, .5), (0, .8), (2, .8)],
    6: [(0, .2), (2, .2), (0, .5), (2, .5), (0, .8), (2, .8)],
    7: [(0, .2), (2, .2), (1, .35), (0, .5), (2, .5), (0, .8), (2, .8)],
    8: [(0, .2), (2, .2), (1, .35), (0, .5), (2, .5), (1, .65), (0, .8), (2, .8)],
    9: [(0, .2), (2, .2), (0, .4), (2, .4), (1, .5), (0, .6), (2, .6), (0, .8), (2, .8)],
    10: [(0, .2), (2, .2), (1, .3), (0, .4), (2, .4), (0, .6), (2, .6), (1, .7), (0, .8), (2, .8)],
}


def suit_polys(suit, k):
    """Suit outline as polygons in a unit box, y down. k in [0, 1] bends the shape."""
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    if suit == "D":
        b = 0.02 + 0.10 * k
        c = [(0.5, 0), (0.92, 0.5), (0.5, 1), (0.08, 0.5)]
        pts = []
        for i in range(4):
            a, d = np.array(c[i]), np.array(c[(i + 1) % 4])
            mid = (a + d) / 2 + (np.array([0.5, 0.5]) - (a + d) / 2) * b * 2
            for u in np.linspace(0, 1, 12, endpoint=False):
                pts.append((1 - u) ** 2 * a + 2 * u * (1 - u) * mid + u ** 2 * d)
        return [np.array(pts)]
    heart_x = 16 * np.sin(t) ** 3
    heart_y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    heart = np.stack([(heart_x + 16) / 32, (heart_y + 12) / 29], 1)
    if suit == "H":
        heart[:, 1] = heart[:, 1] ** (0.9 + 0.3 * k)
        return [heart]
    w = 0.10 + 0.10 * k
    stem = np.array([(0.5 - 0.03, 0.55), (0.5 + 0.03, 0.55), (0.5 + w * .5, 0.88), (0.5 + w * 1.4, 1.0),
                     (0.5 - w * 1.4, 1.0), (0.5 - w * .5, 0.88)])
    if suit == "S":
        sp = heart.copy()
        sp[:, 1] = (1 - sp[:, 1]) * (0.84 + 0.06 * k)
        return [sp, stem]
    r = 0.235 + 0.025 * k
    circ = np.stack([np.cos(t), np.sin(t)], 1) * r
    return [circ + (0.5, r), circ + (r + 0.01, 0.60), circ + (0.99 - r, 0.60), stem,
            np.array([(0.36, 0.42), (0.64, 0.42), (0.6, 0.68), (0.4, 0.68)])]


def draw_suit(mask, suit, cx, cy, w, h, k, flip=False):
    for p in suit_polys(suit, k):
        q = p.copy()
        if flip:
            q[:, 1] = 1 - q[:, 1]
        q = (q - 0.5) * (w, h) + (cx, cy)
        cv2.fillPoly(mask, [np.round(q * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)


def axes(font_path):
    """A variable font's axes in their own order: weight from 300 up (thinner never prints well), width, optical size."""
    try:
        found = ImageFont.truetype(str(font_path), 20).get_variation_axes()
    except OSError:
        return []
    out = []
    for a in found:
        name = (a["name"].decode() if isinstance(a["name"], bytes) else a["name"]).lower()
        kind = 0 if "weight" in name else 1 if "width" in name else 2
        out.append((kind, max(300, a["minimum"]) if kind == 0 else a["minimum"], min(900, a["maximum"]) if kind == 0 else a["maximum"]))
    return out


def rank_glyph(rank, font_path, weight, height_px, squeeze, ten=0.72):
    """The rank as a tight alpha image of the wanted height."""
    f = ImageFont.truetype(str(font_path), 220)
    if weight is not None:                # shares of each axis' range
        f.set_variation_by_axes([lo + (hi - lo) * weight[kind] for kind, lo, hi in axes(font_path)])
    im = Image.new("L", (900, 420), 0)
    d = ImageDraw.Draw(im)
    if rank == "10":                      # real decks set the 1 and the 0 close together
        d.text((40, 40), "1", 255, font=f)
        box = im.getbbox()
        one = im.crop(box)
        z = Image.new("L", (600, 420), 0)
        ImageDraw.Draw(z).text((40, 40), "0", 255, font=f)
        zero = z.crop(z.getbbox())
        gap = 14
        g = Image.new("L", (one.width + gap + zero.width, max(one.height, zero.height)), 0)
        g.paste(one, (0, g.height - one.height))
        g.paste(zero, (one.width + gap, g.height - zero.height))
        squeeze = squeeze * ten
    else:
        d.text((40, 40), rank, 255, font=f)
        g = im.crop(im.getbbox())
    w = max(2, int(round(g.width * height_px / g.height * squeeze)))
    return cv2.resize(np.asarray(g), (w, int(round(height_px))), interpolation=cv2.INTER_AREA)


def _rounded(radius):
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (radius, 0), (W - radius, H), 255, -1)
    cv2.rectangle(m, (0, radius), (W, H - radius), 255, -1)
    for x in (radius, W - radius - 1):
        for y in (radius, H - radius - 1):
            cv2.circle(m, (x, y), radius, 255, -1, cv2.LINE_AA)
    return m


def _ink(img, mask, color):
    a = mask[..., None].astype(np.float32) / 255
    img[:] = img * (1 - a) + np.array(color, np.float32) * a


def draw_back(rng):
    """A made-up back: border, lattice and a center disc. No maker's design."""
    base = np.array([[150, 40, 25], [35, 30, 165], [60, 95, 30], [45, 45, 45], [110, 35, 95]][rng.integers(5)])
    base = np.clip(base + rng.integers(-20, 21, 3), 0, 255).astype(np.float32)
    img = np.full((H, W, 3), rng.uniform(235, 252), np.float32)
    m = int(rng.uniform(2.5, 5) * PX)
    img[m:H - m, m:W - m] = base
    step, th = rng.uniform(3, 7) * PX, int(rng.integers(1, 4))
    pat = np.zeros((H, W), np.uint8)
    slope = rng.uniform(0.7, 1.5)
    for c in np.arange(-H * 2, W + H * 2, step):
        cv2.line(pat, (int(c), 0), (int(c + H * slope), H), 255, th, cv2.LINE_AA)
        if rng.random() < 0.97:
            cv2.line(pat, (int(c), 0), (int(c - H * slope), H), 255, th, cv2.LINE_AA)
    if rng.random() < 0.6:
        cv2.circle(pat, (W // 2, H // 2), int(rng.uniform(8, 18) * PX), 255, th * 3, cv2.LINE_AA)
    inner = np.zeros_like(pat)
    inner[m + 3:H - m - 3, m + 3:W - m - 3] = 1
    _ink(img, pat * inner, (238, 238, 240))
    return img.astype(np.uint8)


def draw_deck(seed, fonts, courts, corners=None, honest=False):
    """One made-up deck: faces [52, H, W, 3] uint8 BGR, index box in mm (x0, y0, x1, y1) per card.

    In half the cards the middle is blank or belongs to another card. The first detector was trained without
    that and learned the pips and court pictures instead of the corner: with a blank middle it fell from 99 to
    70 % (results/diagnosis/gate1_causes.json). honest=True gives every card its own middle, for test decks."""
    rng = np.random.default_rng(seed)
    font = fonts[rng.integers(len(fonts))]
    weight = rng.uniform(0, 1, 3) if axes(font) else None
    rank_h = rng.uniform(6.0, 12.0)
    squeeze = rng.uniform(0.72, 1.12)
    ten = rng.uniform(0.62, 0.95)
    suit_h = min(13.0, rank_h * rng.uniform(0.40, 1.40))     # many real decks print the sign taller than the number
    gap = rng.uniform(0.3, 2.0)
    x_c, y_0 = rng.uniform(4.4, 8.2), rng.uniform(1.6, 5.0)
    col = 0.5 - rng.uniform(0.17, 0.24)   # how close the outer pips come to the index
    k = rng.random()
    aspect = rng.uniform(0.82, 1.08)
    stock = np.array([rng.uniform(232, 253)] * 3) - np.array([rng.uniform(0, 16), rng.uniform(0, 6), 0])
    red = (rng.uniform(15, 60), rng.uniform(10, 45), rng.uniform(170, 225))
    black = [rng.uniform(10, 45)] * 3
    pip = rng.uniform(8, 17)
    four = rng.random() < 0.4             # many shop decks print the index in all four corners
    if corners is not None:
        four = corners == 4
    tall = rng.uniform(0.80, 1.14)        # how far up and down the pips reach
    cx0, cy0, frame = rng.uniform(0.13, 0.20), rng.uniform(0.09, 0.15), rng.random() < 0.3
    outline = rng.random() < 0.4
    faces, boxes = [], []
    for card in CARDS:
        rank, suit = card[:-1], card[-1]
        ink = red if suit in "HD" else black
        middle, lot = card, rng.random()
        if not honest and lot < 0.5:
            middle = None if lot < 0.2 else CARDS[rng.integers(52)]
        mrank, msuit = (middle[:-1], middle[-1]) if middle else ("", "")
        mink = red if msuit in "HD" else black
        img = np.full((H, W, 3), stock, np.float32)
        m = np.zeros((H, W), np.uint8)
        if middle is None:
            pass
        elif mrank in "JQK":
            c = courts[middle]
            x0, y0 = int(cx0 * W), int(cy0 * H)
            img[y0:H - y0, x0:W - x0] = c[y0:H - y0, x0:W - x0] * (stock / 255)
        elif mrank == "A":
            s = rng.uniform(16, 34) * PX
            draw_suit(m, msuit, W / 2, H / 2, s, s * 1.1, k)
        else:
            for xi, y in _PIPS[int(mrank)]:
                draw_suit(m, msuit, (0.5 + (xi - 1) * (0.5 - col)) * W, (0.5 + (y - 0.5) * tall) * H, pip * PX * aspect,
                          pip * PX, k, flip=y > 0.5)
        if frame and middle:
            cv2.rectangle(img, (int(cx0 * W), int(cy0 * H)), (W - int(cx0 * W), H - int(cy0 * H)), (30, 30, 30), 2, cv2.LINE_AA)
        if outline:
            cv2.rectangle(img, (0, 0), (W - 1, H - 1), (30, 30, 30), 3)
        half = np.zeros((H, W), np.uint8)
        g = rank_glyph(rank, font, weight, rank_h * PX, squeeze, ten)
        gx = int(round(max(1.2 * PX, x_c * PX - g.shape[1] / 2)))
        gy = int(round(y_0 * PX))
        half[gy:gy + g.shape[0], gx:gx + g.shape[1]] = g
        sy = y_0 + rank_h + gap + suit_h / 2
        cx = gx + g.shape[1] / 2
        draw_suit(half, suit, cx, sy * PX, suit_h * PX * aspect, suit_h * PX, k)
        ys, xs = np.nonzero(half > 60)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        pad = int(0.8 * PX)
        if four:                          # upright again in the top right corner
            half[y0:y1, W - x1:W - x0] = half[y0:y1, x0:x1]
        both = np.maximum(half, half[::-1, ::-1])
        spots = np.zeros((H, W), np.uint8)
        spots[y0:y1, x0:x1] = 1
        if four:
            spots[y0:y1, W - x1:W - x0] = 1
        spots |= spots[::-1, ::-1]
        if honest or rng.random() < 0.5:  # nothing of the middle inside an index box; not always, or the gap gives it away
            img[spots > 0], m[spots > 0] = stock, 0
        img[cv2.dilate(both, np.ones((2 * pad + 1,) * 2, np.uint8)) > 0] = stock     # clear the stock behind
        _ink(img, np.where(cv2.dilate(both, np.ones((5, 5), np.uint8)) > 0, 0, m).astype(np.uint8), mink)
        _ink(img, both, ink)
        faces.append(np.clip(img, 0, 255).astype(np.uint8))
        boxes.append((x0 / PX, y0 / PX, x1 / PX, y1 / PX))
    return np.stack(faces), np.array(boxes, np.float32), draw_back(rng), _rounded(int(rng.uniform(2.5, 4) * PX)), four


def svg(path, w=W, h=H, font=None, text=None):
    """Render a card. Its letters ask for Arial, which only some computers have, so every one uses Arimo,
    or the font file given. text: the SVG itself, for a card that is cut out of the file at path."""
    import resvg_py
    if font is None:
        font = next(q for q in Path(path).parents if (q / "arimo/Arimo.ttf").exists()) / "arimo/Arimo.ttf"
        family = "Arimo"
    else:
        family = ImageFont.truetype(str(font), 20).getname()[0]
    s = Path(path).read_text(encoding="utf8") if text is None else text
    s = re.sub(r'(width|height)="([\d.]+)pt"', r'\1="\2"', s, count=2)
    s = re.sub(r'font-family:[^;"]*', f"font-family:{family}", s)
    s = re.sub(r'font-family="[^"]*"', f'font-family="{family}"', s)
    units = {} if text is None else {"dpi": 96}     # without it resvg draws nothing for a picture sized in mm
    im = cv2.imdecode(np.frombuffer(bytes(resvg_py.svg_to_bytes(
        svg_string=s, width=w * 2, skip_system_fonts=True, font_files=[str(font)], **units)), np.uint8), -1)
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = im[..., 3:] / 255
    return (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8)


def original_deck(paths, right):
    """A published deck as it is. The index box is measured from the ink in the corner.

    right: how far in from the left edge the index can reach, mm. Marks that touch the strip's
    border (the card outline, a center pip, the court frame) are not part of the index."""
    faces, boxes = [], []
    for card in CARDS:
        img = svg(paths[card])
        ink = 255 - img.min(2).astype(np.int32) > 90
        strip = ink[:int(26 * PX), :int(right * PX)]
        _, _, st, _ = cv2.connectedComponentsWithStats(strip.astype(np.uint8), connectivity=8)
        keep = [s for s in st[1:] if s[4] > 60 and s[0] > 0 and s[1] > 0
                and s[0] + s[2] < strip.shape[1] and s[1] + s[3] < strip.shape[0]]
        assert keep, f"{card}: index not found"
        x0, y0 = min(s[0] for s in keep), min(s[1] for s in keep)
        x1, y1 = max(s[0] + s[2] for s in keep), max(s[1] + s[3] for s in keep)
        assert y1 - y0 > 13 * PX, f"{card}: only the rank or only the suit was found"    # a Q can touch its suit
        faces.append(img)
        boxes.append((x0 / PX, y0 / PX, x1 / PX, y1 / PX))
    return np.stack(faces), np.array(boxes, np.float32)


SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def split_sheet(sheet, w=W, h=H):
    """Cut a sheet of cards: {card: (face, index, outline)}, each an SVG of w x h.

    A rounded rectangle is a card's outline, the rows from the top are the suits in SUITS' order and
    the letters on a card are its rank. Its index is the letters and the smallest picture (the suit sign)
    of its upper half. The lower corner gets that same index turned half way round, in place of its own,
    so that one box fits both corners. index is the card with nothing but the two; outline is the card's
    shape in black."""
    parts = list(ET.fromstring(sheet.encode()).find(f"{{{SVG_NS}}}g"))

    def num(e, *keys):
        return [float(e.get(k)) for k in keys]

    def middle(e):
        t = e.find(f".//{{{SVG_NS}}}text")
        if t is not None:
            return num(t, "x", "y")
        x, y, ew, eh = num(e, "x", "y", "width", "height")
        return x + ew / 2, y + eh / 2

    outlines = [e for e in parts if e.tag == f"{{{SVG_NS}}}rect" and e.get("rx")]
    rows = sorted({float(e.get("y")) for e in outlines})
    out = {}
    for o in outlines:
        x, y, cw, ch = num(o, "x", "y", "width", "height")
        mine = [e for e in parts if x < middle(e)[0] < x + cw and y < middle(e)[1] < y + ch]
        letters = [e for e in mine if e.find(f".//{{{SVG_NS}}}text") is not None]
        ranks = {e.find(f".//{{{SVG_NS}}}text").text for e in letters}
        pictures = sorted((e for e in mine if e.tag == f"{{{SVG_NS}}}image"), key=lambda e: np.prod(num(e, "width", "height")))
        signs = pictures[:2]
        assert len(letters) == 2 and len(ranks) == 1 and len(signs) == 2, f"card at {x}, {y}: index not found"
        card = ranks.pop() + SUITS[rows.index(y)]
        assert card not in out, f"{card}: twice on the sheet"
        upper = [e for e in letters + signs if middle(e)[1] < y + ch / 2]
        assert len(upper) == 2 and sum(e in letters for e in upper) == 1, f"{card}: not one index in each half"
        turned = ET.Element(f"{{{SVG_NS}}}g", transform=f"rotate(180 {x + cw / 2} {y + ch / 2})")
        turned.extend(upper)
        rest = [e for e in mine if e in upper or e not in letters + signs]

        def cut(elements):
            root = ET.Element(f"{{{SVG_NS}}}svg", width=str(w), height=str(h), viewBox=f"{x} {y} {cw} {ch}",
                              preserveAspectRatio="none")
            root.extend(elements)
            return ET.tostring(root, encoding="unicode")

        def shape(color):
            return ET.Element(o.tag, dict(o.attrib, fill=color, stroke="none"))

        out[card] = cut(rest + [turned]), cut([shape("#ffffff")] + upper + [turned]), cut([shape("#000000")])
    return out


def both_corners_box(ink):
    """One box in pixels (x0, y0, x1, y1) that holds the index of both corners: the top left one, and
    the bottom right one turned half way round. ink: a mask of the card with nothing but its indexes."""
    h, w = ink.shape
    found = []
    for turned in (ink, ink[::-1, ::-1]):
        ys, xs = np.nonzero(turned[:h // 2, :w // 2])
        assert len(xs) and xs.max() < w // 2 - 1 and ys.max() < h // 2 - 1, "index not found in its corner"
        found.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    a = np.array(found)
    return (*a[:, :2].min(0), *a[:, 2:].max(0))


def sheet_deck(path, font):
    """A published deck that is one SVG sheet, its letters set in the given font: faces, boxes, alpha."""
    cuts = split_sheet(Path(path).read_text(encoding="utf8"))
    assert sorted(cuts) == sorted(CARDS), "the sheet does not hold one of each card"
    faces, boxes = [], []
    for card in CARDS:
        face, index, outline = (svg(path, font=font, text=s) for s in cuts[card])
        x0, y0, x1, y1 = both_corners_box(255 - index.min(2).astype(np.int32) > 60)
        for turn in (1, -1):              # nothing else, such as a pip or a frame, inside either corner's box
            d = face[::turn, ::turn][y0:y1, x0:x1].astype(np.int32) - index[::turn, ::turn][y0:y1, x0:x1]
            assert np.abs(d).max() <= 8, f"{card}: something besides the index is inside its box"
        faces.append(face)
        boxes.append((x0 / PX, y0 / PX, x1 / PX, y1 / PX))
    return np.stack(faces), np.array(boxes, np.float32), 255 - outline[..., 0]


def masa_path(art):
    return Path(art) / "masa-ottii_PlayingCardsSVG/AllCards.svg"


def knoll_paths(art):
    d = Path(art) / "notpeter_Vector-Playing-Cards/cards-svg"
    return {c: d / f"{c}.svg" for c in CARDS}


def spatz_paths(art):
    d = Path(art) / "saulspatz_SVGCards/Decks/Vertical2/svgs"
    s = {"S": "spade", "H": "heart", "D": "diamond", "C": "club"}
    r = {"A": "Ace", "J": "Jack", "Q": "Queen", "K": "King"}
    return {c: d / f"{s[c[-1]]}{r.get(c[:-1], c[:-1])}.svg" for c in CARDS}


FONTS = {"train": "fonts", "dev": "fonts_dev", "test": "fonts_test"}
SEED0 = {"train": 0, "dev": 70_000, "test": 80_000}
MASA = 100                        # the sheet's deck is test_100


def deck_name(kind, seed):
    return f"{'test' if kind == 'masa' else kind}_{seed:03d}"


def _one(args):
    kind, seed, art, out = args
    art = Path(art)
    if kind in FONTS:
        z = np.load(Path(out) / "courts_cache.npz")
        courts = {c: z[c] for c in z.files}
        fonts = sorted((art / FONTS[kind]).glob("*.ttf"))
        if kind != "train":               # each kept-apart font once
            fonts = [fonts[seed % len(fonts)]]
        faces, boxes, back, alpha, four = draw_deck(SEED0[kind] + seed, fonts, courts,
                                                    None if kind == "train" else 2, kind != "train")     # film.py knows two corners a card
    elif kind == "masa":
        font = sorted((art / FONTS["test"]).glob("*.ttf"))[0]     # the first by name, a sans
        faces, boxes, alpha = sheet_deck(masa_path(art), font)
        back, four = draw_back(np.random.default_rng(900 + seed)), False
    else:
        faces, boxes = original_deck(*{"knoll": (knoll_paths(art), 12.5),
                                       "spatz": (spatz_paths(art), 18.5)}[kind])
        rng = np.random.default_rng(900 + seed)
        back, alpha, four = draw_back(rng), _rounded(int(3 * PX)), False
    name = deck_name(kind, seed)
    np.savez(Path(out) / f"{name}.npz", faces=faces, boxes=boxes, back=back, alpha=alpha, four=four)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="art")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=160)
    ap.add_argument("--kind", choices=["train", "dev", "test"], default="train", help="dev, test: one deck for each font kept apart")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    # the 12 court pictures are the slow part (SVG): render them once, not once per deck
    paths = {c: p for c, p in knoll_paths(a.art).items() if c[0] in "JQK"}
    cache = Path(a.out) / "courts_cache.npz"
    if not cache.exists():
        with ProcessPoolExecutor(a.jobs) as ex:
            np.savez(cache, **dict(zip(paths, ex.map(svg, paths.values()))))
    if a.kind == "train":
        jobs = [("knoll", 0, a.art, a.out), ("spatz", 0, a.art, a.out)] + [("train", s, a.art, a.out) for s in range(a.train)]
    else:
        jobs = [(a.kind, s, a.art, a.out) for s in range(len(list((Path(a.art) / FONTS[a.kind]).glob("*.ttf"))))]
    if a.kind == "test":
        jobs.append(("masa", MASA, a.art, a.out))
    jobs = [j for j in jobs if not (Path(a.out) / f"{deck_name(j[0], j[1])}.npz").exists()]
    with ProcessPoolExecutor(a.jobs) as ex:
        for n in ex.map(_one, jobs):
            print(n, flush=True)


if __name__ == "__main__":
    main()
