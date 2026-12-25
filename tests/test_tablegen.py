"""The generator's geometry: nothing mirrored, labels where the ink is, hidden things not labeled."""
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tablegen"))
import compose as C  # noqa: E402
import decks as D  # noqa: E402
import render as R  # noqa: E402


@pytest.fixture(scope="module")
def deck():
    rng = np.random.default_rng(0)
    faces = np.full((52, D.H, D.W, 3), 245, np.uint8)
    boxes = np.zeros((52, 4), np.float32)
    for i in range(52):                         # an L shape: it has no mirror symmetry
        cv2.rectangle(faces[i], (15, 15), (22, 80), (0, 0, 0), -1)
        cv2.rectangle(faces[i], (15, 73), (45, 80), (0, 0, 0), -1)
        faces[i] = np.minimum(faces[i], faces[i][::-1, ::-1])
        boxes[i] = (3, 3, 9.2, 16.2)
    return {"faces": faces, "boxes": boxes, "back": D.draw_back(rng), "alpha": D._rounded(15)}


def scene(deck, ss=2.0, seed=3):
    rng = np.random.default_rng(seed)
    sc = R.Scene(R.overhead(300, 650, size=(900, 600)), rng, deck, R.ChipStyle(rng), ss)
    sc.felt((60, 90, 30))
    return sc, rng


def test_not_mirrored(deck):
    sc, rng = scene(deck)
    sc.card(R.Card(0, 0, 0.0, 5, uid=1))
    gray = cv2.cvtColor(np.clip(sc.img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    tex = cv2.cvtColor(deck["faces"][5], cv2.COLOR_BGR2GRAY)
    tex = cv2.resize(tex, None, fx=6 / D.PX, fy=6 / D.PX)[20:-20, 20:-20]
    right = cv2.matchTemplate(gray, tex, cv2.TM_CCOEFF_NORMED).max()
    wrong = cv2.matchTemplate(gray, tex[:, ::-1].copy(), cv2.TM_CCOEFF_NORMED).max()
    assert right > 0.9 and right > wrong + 0.3


@pytest.mark.parametrize("rot", [0.0, 0.7, np.pi / 2, 2.5])
def test_index_box_sits_on_the_ink(deck, rot):
    sc, rng = scene(deck)
    c = R.Card(10, -5, rot, 7, uid=1)
    sc.card(c)
    lab = [q for q in C.labels(sc, [c], [], deck["boxes"], (900, 600), 2.0) if q[0] == 7]
    assert len(lab) == 2
    dark = np.clip(sc.img, 0, 255).astype(np.uint8).max(2) < 60
    on_card = sc.ids == 1
    inside = np.zeros_like(dark)
    for _, x, y, w, h, _ in lab:
        inside[int(y * 2) - 4:int((y + h) * 2) + 4, int(x * 2) - 4:int((x + w) * 2) + 4] = True
    ink = dark & on_card
    assert ink.sum() > 200 and (ink & inside).sum() / ink.sum() > 0.97


def test_four_corner_deck_gets_four_labels(deck):
    sc, rng = scene(deck)
    c = R.Card(0, 0, 0.4, 9, uid=1)
    sc.card(c)
    assert len(C.labels(sc, [c], [], deck["boxes"], (900, 600), 2.0, four=True)) == 4


def test_covered_index_is_not_labeled(deck):
    sc, rng = scene(deck)
    a, b = R.Card(0, 0, 0, 1, uid=1), R.Card(20, 0, 0, 2, uid=2)     # b covers a's lower right index
    sc.card(a)
    sc.card(b)
    lab = C.labels(sc, [a, b], [], deck["boxes"], (900, 600), 2.0)
    assert sorted(q[0] for q in lab) == [1, 2, 2]


def test_stack_height_shows_from_the_side_not_from_above():
    rng = np.random.default_rng(0)
    top = R.overhead(900, 650)
    t = np.linspace(0, 2 * np.pi, 64)
    ring = np.stack([R.CHIP_R * np.cos(t), R.CHIP_R * np.sin(t)], 1)

    def size(cam, n):
        p = np.concatenate([cam.project(np.column_stack([ring, 0 * t + z])) for z in (0, n * R.CHIP_H)])
        return np.ptp(p, 0)
    assert np.abs(size(top, 5) - size(top, 1)).max() < 3
    side = R.Camera((0, -600, 100), (0, 0, 8), 2.05 * 600, (1280, 720), up=(0, 0, 1))
    assert size(side, 5)[1] - size(side, 1)[1] > 20


def test_stack_label_matches_the_chips():
    img, lab, elev, ppm = C.stack_crop(5, "train", None, n_chips=3)
    assert img.shape == (C.STACK_IN, C.STACK_IN, 3) and (lab[:3] > 0).all() and (lab[3:] == 0).all()


def test_sheet_is_cut_into_its_cards():
    ns = 'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
    parts = []
    for row, suit in enumerate("SH"):
        for col, rank in enumerate(("K", "2")):        # columns out of rank order
            x, y = 100 * col, 150 * row
            parts.append(f'<rect x="{x}" y="{y}" width="90" height="130" rx="5" fill="#fff" stroke="#000"/>')
            for dx, dy in ((10, 20), (80, 110)):
                parts.append(f'<g><text x="{x + dx}" y="{y + dy}">{rank}</text></g>')
            for dx, dy, size in ((30, 40, 40), (5, 25, 8), (75, 90, 8)):
                parts.append(f'<image x="{x + dx}" y="{y + dy}" width="{size}" height="{size}" xlink:href="{suit}{rank}{size}"/>')
    cuts = D.split_sheet(f'<svg {ns}><g>{"".join(parts)}</g></svg>')
    assert sorted(cuts) == ["2H", "2S", "KH", "KS"]
    face, index, outline = cuts["2H"]
    assert 'viewBox="100.0 150.0 90.0 130.0"' in face and f'width="{D.W}" height="{D.H}"' in face
    assert face.count('href="H240"') == 1 and face.count('href="H28"') == 2 and "HK" not in face and "S2" not in face
    assert index.count('href="H28"') == 2 and "H240" not in index and index.count(">2</") == 2
    for s in (face, index):                        # the lower corner is the upper one, turned about the middle
        assert "rotate(180 145.0 215.0)" in s and 'x="180" y="260"' not in s and 'x="175" y="240"' not in s
    assert 'fill="#000000"' in outline and "image" not in outline


def test_one_box_holds_both_corner_indexes():
    ink = np.zeros((100, 80), bool)
    ink[10:30, 5:15] = True
    ink[100 - 32:100 - 11, 80 - 14:80 - 4] = True      # the other corner, a little off the half turn
    assert D.both_corners_box(ink) == (4, 10, 15, 32)
    assert D.deck_name("masa", D.MASA) == "test_100" and D.deck_name("test", 0) == "test_000"


def test_training_views_stay_off_the_horizon(deck, monkeypatch):
    """A slanted view towards the horizon once covered hundreds of tables: thousands of stacks, and the worker died."""
    class Seen(Exception):
        pass

    def scene_only(cam, *_):
        raise Seen(cam)

    def area(seed):
        with pytest.raises(Seen) as e:
            C.table(seed, "train", "none", window=(640, 640))
        cam, p = e.value.args[0], []
        for u, v in ((0, 0), (640, 0), (640, 640), (0, 640)):
            d = cam.R.T @ np.array([(u - cam.c[0]) / cam.f, (v - cam.c[1]) / cam.f, 1.0])
            p.append(cam.eye + d * (-cam.eye[2] / d[2]) if d[2] < 0 else (np.inf,) * 3)
        w = np.array(p)[:, :2]
        return np.inf if np.isinf(w).any() else np.prod(np.ptp(w, 0)) / (900 * 506)

    monkeypatch.setattr(C, "load_deck", lambda *_: deck)
    monkeypatch.setattr(C.R, "Scene", scene_only)
    new = np.array([area(s) for s in range(1500)])
    monkeypatch.setattr(C, "MAX_AREA", np.inf)
    monkeypatch.setattr(C, "MIN_DOWN", -1)
    old = np.array([area(s) for s in range(1500)])
    assert new.max() <= C.MAX_AREA and old.max() > 50     # the fault is there without the limit
    assert np.mean(new != old) < 0.02                     # and only the few broken views change


def test_the_fullest_table_fits_under_the_box_limit(deck, monkeypatch):
    """26 cards is the most one deck and three spots allow; with four corners each the board must return 110 boxes."""
    import full_table as F
    from rules import hand_total
    for who, deal in F.DEAL.items():                      # nobody draws a card the rules don't give
        ranks = deal.split()
        assert all(hand_total([r + "S" for r in ranks[:i]])[0] < (17 if who == "dealer" else 21) for i in range(1, len(ranks)))
    dealt = " ".join(F.DEAL.values()).split()
    assert len(dealt) == 26 and all(dealt.count(r) <= 4 for r in dealt)
    values = sorted(min(10, v) for v in range(1, 14) for _ in range(4))
    assert sum(values[:22]) <= 3 * 20 + 16 < sum(values[:23])         # before the last cards at most 22: 26 is the most
    monkeypatch.setattr(C, "load_deck", lambda *_: {**deck, "four": False})
    limit = int(re.search(r"^MAX_BOXES = (\d+)", (Path(C.__file__).parents[1] / "board/imsdk_source.py").read_text(), re.M)[1])
    for group, n in F.GROUPS.items():
        assert len(F.picture(1, "none", group)[1]) == n < limit
