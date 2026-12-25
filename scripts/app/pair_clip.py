"""Make a replay folder for the app from two generated views of one event.

    python scripts/app/pair_clip.py --top table_top_1.mp4 --side table_side_1.mp4 --layouts DIR --out DIR

DIR/table_top and DIR/table_side hold the plain layouts' truth.json (camera and events). The two videos were
generated apart, so their hands differ a little; both follow one script. Card boxes come from that script and
only serve --oracle. Label: AI-generated.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "tablegen")]
from compose import CLASSES  # noqa: E402

INDEX_MM = (6.5, 12.5)          # from a card's corner to the middle of its index


def homography(camera, size):
    """Table mm at z = 0 to pixels, from Blender's camera (meters, looks down its -z)."""
    m, (w, h) = np.array(camera["matrix"]), size
    rot, eye = np.stack([m[:3, 0], -m[:3, 1], -m[:3, 2]]), m[:3, 3] * 1000
    f = camera["lens"] / camera["sensor"] * w
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]) @ np.column_stack([rot[:, 0], rot[:, 1], -rot @ eye])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top", required=True, type=Path)
    ap.add_argument("--side", required=True, type=Path)
    ap.add_argument("--layouts", required=True, type=Path)
    ap.add_argument("--take", default="take6")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plans = {v: json.loads((a.layouts / f"table_{v}" / a.take / "truth.json").read_text()) for v in ("top", "side")}
    counts = []
    for source, name in ((a.top, "overhead"), (a.side, "side")):
        shutil.copyfile(source, a.out / f"{name}.mp4")
        counts.append(int(cv2.VideoCapture(str(source)).get(cv2.CAP_PROP_FRAME_COUNT)))
    top, events = plans["top"], {e["name"]: e for e in plans["top"]["events"]}
    w, h = top["size"]
    ppm = top["camera"]["lens"] / top["camera"]["sensor"] * w / (top["camera"]["matrix"][2][3] * 1000)
    last, frames = top["frames"][-1]["boxes"], []
    for i in range(min(counts)):
        t, boxes = i / top["fps"], []
        for key, (x0, y0, x1, y1) in last.items():
            kind, name = key.split("_")
            if kind == "card" and (name != "4C" or t > events["card_dealt"]["t"] + 0.6):
                u, v = x0 * w + INDEX_MM[0] * ppm, y0 * h + INDEX_MM[1] * ppm
                boxes.append([CLASSES.index(name), round(u - 9, 1), round(v - 15, 1), 18, 30])
            elif kind == "chip" and name in ("s12", "s21"):
                boxes.append([CLASSES.index("chip_green" if name == "s12" else "chip_red"),
                              *(round(q, 1) for q in (x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h))])
        late = t >= events["late_chip"]["t"]
        frames.append({"boxes": boxes, "hands": [], "stacks": [
            {"x": -350, "y": -195, "chips": ["green"] * 3}, {"x": -50, "y": -195, "chips": ["red"] * (3 if late else 2)}]})
    truth = {"fps": top["fps"], "data": "AI-generated", "classes": CLASSES, "events": top["events"], "frames": frames,
             "card_boxes": {k[5:]: [round(q * s, 1) for q, s in zip(b, (w, h, w, h))] for k, b in last.items() if k.startswith("card_")},
             "cameras": {name: {"size": plans[v]["size"], "table_mm_to_px": homography(plans[v]["camera"], plans[v]["size"]).tolist()}
                         for name, v in (("overhead", "top"), ("side", "side"))}}
    shutil.copyfile(a.layouts / "table_top" / a.take / "ref.mp4", a.out / "control.mp4")
    (a.out / "truth.json").write_text(json.dumps(truth))
    print(f"{a.out}: {len(frames)} frames")


if __name__ == "__main__":
    main()
