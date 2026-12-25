"""The two sample clips through the whole app, from the boxes the board saved: the alerts the README promises."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/app"), str(ROOT / "scripts/board"), str(ROOT / "scripts/table")]
import server  # noqa: E402
from imsdk_source import BoardModels  # noqa: E402


@pytest.mark.parametrize("name, kind, spot", [("late-chip", "late_bet", 2), ("swapped-card", "card_swap", None)])
def test_a_sample_raises_its_alert_and_no_other(name, kind, spot):
    clip = ROOT / "samples" / name
    source = server.Replay(clip, boxes=clip / "boxes.jsonl")
    engine = server.Engine(source, BoardModels(ROOT / "models/stack.onnx"), fast=True, loop=False, find_hands=True)
    for frame in source.frames():
        engine.process(frame, frame.t)
    assert [e["type"] for e in engine.alerts] == [kind]
    assert spot is None or engine.alerts[0]["spot"] == spot
    assert engine.count == len((clip / "boxes.jsonl").read_text().splitlines())
