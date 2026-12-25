"""Score the detector and the whole chain on the generated pair (clips A and B), by the marks in results/MARKS.md.

    python scripts/score_pair.py --clip pair1 --models runs --out r.json        # pair1: scripts/app/pair_clip.py
The frames and corners that count were fixed before any detector existed: 368 corner reads on clip A. With
--control VIDEO the plain Blender layout of the same scene is read the same way. The label is "AI-generated":
frames of one clip look alike, so this is a yes or no, never an accuracy figure.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "app"), str(HERE / "table")]
from hands import HandFinder  # noqa: E402
from layout import Layout  # noqa: E402
from ledger import ALERTS, Ledger  # noqa: E402
from observe import Frame, Observer, OracleModels, TorchModels  # noqa: E402
from server import Replay  # noqa: E402

BEFORE, AFTER = range(0, 10), range(101, 145)               # settled frames, no hand near
CORNERS = {"before": ["KH a", "8C a", "8C b", "10S a", "7D a", "7D b"],
           "after": ["KH a", "8C a", "8C b", "10S a", "7D a", "4C a", "4C b"]}      # a: top left, b: bottom right
NEAR_PX = 20.0
FACES = {1: {"KH", "8C"}, 2: {"10S", "7D", "4C"}}
LATE_CHIP_S = 3.5                                           # clip B: the fingers let go at frame 84


def corner_places(truth):
    """Where each corner is in clip A's pixels: from the script's boxes, which hold the index at the top left."""
    names, out = truth["classes"], {}
    for c, x, y, w, h in truth["frames"][-1]["boxes"]:
        if names[c] in {"KH", "8C", "10S", "7D", "4C"}:
            out[f"{names[c]} a"] = (x + w / 2, y + h / 2)
    for name, (x0, y0, x1, y1) in truth["card_boxes"].items():
        ax, ay = out[f"{name} a"]
        out[f"{name} b"] = (x1 - (ax - x0), y1 - (ay - y0))
    return out


def read_corners(source, models, video=None):
    places, reads = corner_places(source.truth), defaultdict(list)
    cap, n = cv2.VideoCapture(str(video or source.folder / "overhead.mp4")), 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        part = "before" if n in BEFORE else "after" if n in AFTER else None
        if part:
            boxes = [b for b in models.detect(Frame(n, n / source.fps, img, None, source.frame_truth[min(n, len(source.frame_truth) - 1)]))
                     if not b.name.startswith("chip_") and b.name != "back"]
            for corner in CORNERS[part]:
                on = [b for b in boxes if np.hypot(*np.subtract(b.center, places[corner])) <= NEAR_PX]
                reads[corner].append(max(on, key=lambda b: b.score).name if on else None)
        n += 1
    total = Counter("missed" if r is None else "right" if r == corner.split()[0] else "wrong" for corner, v in reads.items() for r in v)
    votes = {corner: Counter(r for r in v if r).most_common(1) for corner, v in reads.items()}
    cards = defaultdict(Counter)
    for corner, v in reads.items():
        cards[corner.split()[0]].update(r for r in v if r)
    n = sum(total.values())
    return {"corner_reads": n, **{k: total[k] for k in ("right", "wrong", "missed")}, "right_share": round(total["right"] / n, 4),
            "by_corner": {c: {"right": sum(r == c.split()[0] for r in v), "of": len(v), "vote": votes[c][0][0] if votes[c] else None}
                          for c, v in reads.items()},
            "cards_right_by_vote": sum(bool(v) and v.most_common(1)[0][0] == card for card, v in cards.items()), "cards": len(cards)}


def whole_chain(source, models):
    """Both clips through the app's own path: found hands, the stack reader and the ledger."""
    observer = Observer(source.views["overhead"], source.views["side"], models, HandFinder(source.views["overhead"]).look)
    ledger, alerts, wrong = Ledger(Layout()), [], set()
    for frame in source.frames():
        alerts += [e for e in ledger.step(observer.observe(frame)) if e["type"] in ALERTS]
        for spot, faces in FACES.items():
            wrong |= {(spot, f) for f in ledger.hands[spot].faces() if f != "back" and f not in faces}
    hit = next((e for e in alerts if (e["type"], e["spot"]) == ("late_bet", 2)), None)
    return {"alerts": [(e["type"], e["spot"], round(e["t_event"], 3)) for e in alerts],
            "late_chip_error_s": round(hit["t_event"] - LATE_CHIP_S, 3) if hit else None,
            "wrong_cards_settled": sorted(wrong), "final_hands": {s: sorted(ledger.hands[s].faces()) for s in FACES}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clip", required=True, type=Path)
    brain = ap.add_mutually_exclusive_group(required=True)
    brain.add_argument("--models")
    brain.add_argument("--oracle", action="store_true", help="known answers: tests this script only")
    ap.add_argument("--yolox", default=str(HERE.parent / "vendor/YOLOX"))
    ap.add_argument("--control", type=Path, help="the plain layout's video")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    source, models = Replay(a.clip), OracleModels() if a.oracle else TorchModels(a.models, a.yolox)
    control = a.control or a.clip / "control.mp4"
    report = {"label": "AI-generated", "models": a.models or "oracle", "clip_a": read_corners(source, models),
              "control_plain_layout": read_corners(source, models, control) if control.is_file() else None,
              "whole_chain": whole_chain(source, models)}
    clip, chain = report["clip_a"], report["whole_chain"]
    report["marks"] = {
        "at least 95 % of 368 corners right": clip["right_share"] >= 0.95,
        "all five cards right by vote": clip["cards_right_by_vote"] == clip["cards"] == 5,
        "no wrong card settled": not chain["wrong_cards_settled"],
        "late chip dated within 0.2 s": chain["late_chip_error_s"] is not None and abs(chain["late_chip_error_s"]) <= 0.2,
        "one alert and no other": len(chain["alerts"]) == 1}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
