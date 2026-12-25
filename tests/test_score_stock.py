"""The stock-footage scorer on hand-made cases: a right, a wrong, a missed and an unreadable card."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_stock import factors, judge, summary  # noqa: E402


def card(face, x, y, h=68, readable=True):
    return {"face": face, "corners": [{"x": x, "y": y, "h": h, "readable": readable}]}


def test_verdicts():
    cards = [card("7S", 100, 100), card("KD", 400, 100), card("2C", 700, 100), card("9H", 900, 100, readable=False),
             card("?", 1100, 100)]
    boxes = [("7S", 0.9, 52, 50), ("AH", 0.5, 50, 52), ("KH", 0.8, 200, 50), ("9H", 0.9, 450, 50), ("3C", 0.9, 50, 300)]
    verdicts, stray = judge(cards, boxes, 0.5)
    assert [(v["face"], v["verdict"]) for v in verdicts] == [("7S", "right"), ("KD", "wrong"), ("2C", "missed")]
    assert [b[0] for b in stray] == ["3C"]              # a box on an unreadable corner is not stray, nor judged
    assert summary(verdicts)["right_share"] == round(1 / 3, 4)


def test_one_factor_per_clip_and_never_larger():
    labels = {"a_01": {"cards": [card("7S", 0, 0, 68)]}, "a_02": {"cards": [card("7S", 0, 0, 68)]},
              "b_01": {"cards": [card("7S", 0, 0, 20)]}}
    assert factors(labels) == {"a": 0.5, "b": 1.0}
