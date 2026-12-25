"""The hand finder on drawn felt: an arm, its shadow, things put down, and a thin leftover at the edge."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/app"), str(ROOT / "scripts")]
from hands import HandFinder  # noqa: E402
from observe import View  # noqa: E402

VIEW = View([[1, 0, 480], [0, -1, 270], [0, 0, 1]], (960, 540))         # 1 px per mm, the center at (0, 0)
FELT, SKIN, SLEEVE, CARD = (62, 92, 34), (120, 150, 205), (60, 40, 35), (235, 235, 235)


def table(card=None):
    img = np.full((540, 960, 3), FELT, np.uint8)
    cv2.rectangle(img, (200, 100), (263, 188), CARD, -1)
    if card:
        cv2.rectangle(img, card, (card[0] + 63, card[1] + 88), CARD, -1)
    return img


def reach(img, palm, start, skin=SKIN):
    cv2.line(img, start, palm, SLEEVE, 70)
    cv2.circle(img, palm, 48, skin, -1)
    return img


@pytest.fixture
def finder():
    f = HandFinder(VIEW)
    for i in range(20):
        assert f(table(), i / 30) == []
    return f


def hands(discs, kind="hand"):
    return [d for d in discs if d["kind"] == kind]


@pytest.mark.parametrize("skin", [(120, 150, 205), (45, 65, 105), (240, 240, 240)])         # two skins and a white glove
def test_the_far_end_is_the_hand_and_the_rest_is_arm(finder, skin):
    found = finder(reach(table(), (600, 300), (700, 0), skin), 0.7)
    hand, = hands(found)
    assert np.hypot(hand["x"] - 120, hand["y"] + 30) < 25 and 45 <= hand["r"] <= 75
    arms = hands(found, "arm")
    assert arms and all(a["y"] > hand["y"] for a in arms)
    x, y = 680 - 480, 270 - 60                          # a point on the sleeve is covered
    assert any(np.hypot(a["x"] - x, a["y"] - y) < a["r"] + 10 for a in arms)


def test_a_shadow_is_no_hand(finder):
    img = table()
    img[:, 500:640] = (img[:, 500:640] * 0.6).astype(np.uint8)
    assert finder(img, 0.7) == []


def test_a_card_put_down_joins_the_table(finder):
    for i in range(6):
        assert hands(finder(reach(table((560, 250)), (600, 300), (700, 0)), 0.7 + i / 30))
    for i in range(20):
        assert finder(table((560, 250)), 0.9 + i / 30) == []
    hand, = hands(finder(reach(table((560, 250)), (300, 300), (300, 540)), 1.7))
    assert np.hypot(hand["x"] + 180, hand["y"] + 30) < 25


def test_a_resting_hand_never_becomes_table(finder):
    for i in range(90):
        assert hands(finder(reach(table(), (600, 300), (700, 0)), 0.7 + i / 30))
    assert finder(table(), 3.8) == []


def test_a_thin_leftover_is_no_hand(finder):
    img = table()
    cv2.line(img, (600, 90), (800, 0), SLEEVE, 12)
    assert finder(img, 0.7) == []


def test_a_clip_that_starts_over(finder):
    assert hands(finder(reach(table(), (600, 300), (700, 0)), 0.7))
    assert finder(table((560, 250)), 0.0) == []


def test_an_arm_that_pauses_leaves_no_ghost(finder):
    """Its deep shadow used to be learned as table, so the lit felt read as a hand for the rest of the round."""
    img = table()
    shadow = np.zeros(img.shape[:2], np.uint8)
    cv2.line(shadow, (740, 0), (640, 300), 1, 90)
    img[shadow > 0] = (img[shadow > 0] * 0.55).astype(np.uint8)
    img = reach(img, (600, 300), (700, 0))
    for i in range(45):
        assert hands(finder(img, 0.7 + i / 30))
    assert [finder(table(), 2.3 + i / 30) for i in range(5)] == [[]] * 5


def test_bare_felt_that_comes_back_is_not_new(finder):
    """A card at the picture's edge is part of the table; taking it away uncovers nothing new."""
    for i in range(40):
        finder(table((897, 200)), 0.7 + i / 30)
    assert finder(table(), 2.1) == []
