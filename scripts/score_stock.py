"""Read the cards in real stock footage and compare with blind labels, card by card.

    python scripts/score_stock.py --ckpt runs/s/last.pth --frames DIR --labels a.json b.json --out r.json [--sheet s.jpg]

The labels come from readers who never saw the detector's output. Each clip is shrunk by one factor, so its
usual corner is as tall as on our table (34 px at 2.13 px per mm), and never enlarged. A labeled card counts
when at least one of its corners can be read in that frame alone. It is "right" when the best box on its
corners names it, "wrong" when that box names another card, else "missed". Boxes away from every labeled
corner are "stray": counted, not judged, because the far cards in these clips have no label.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

CORNER_PX = 34.0                    # the usual index height in our own pictures
SMALLEST_PX = 20.0                  # the plan's mark applies from this height up
NEAR = 0.7                          # a box this many index heights from a corner's center is on it


def clip_of(name):
    return name.rsplit("_", 1)[0]


def factors(labels):
    heights = defaultdict(list)
    for name, frame in labels.items():
        for card in frame["cards"]:
            heights[clip_of(name)] += [q["h"] for q in card["corners"]]
    return {clip: min(1.0, CORNER_PX / float(np.median(h))) for clip, h in heights.items()}


def judge(cards, boxes, k):
    """cards as labeled, boxes [(face, score, x, y)] in the shrunk picture. Returns verdicts and stray boxes."""
    used, verdicts = set(), []
    for card in cards:
        on = [i for i, (_, _, x, y) in enumerate(boxes) for q in card["corners"] + card.get("partial_corners", [])
              if np.hypot(x - q["x"] * k, y - q["y"] * k) <= NEAR * q.get("h", CORNER_PX / k) * k]
        used |= set(on)
        clear = [q for q in card["corners"] if q["readable"]]
        if card["face"] == "?" or not clear:
            continue
        best = max(on, key=lambda i: boxes[i][1], default=None)
        verdict = "missed" if best is None else "right" if boxes[best][0] == card["face"] else "wrong"
        verdicts.append({"face": card["face"], "read": None if best is None else boxes[best][0], "verdict": verdict,
                         "px": round(max(q["h"] for q in clear) * k, 1)})
    return verdicts, [boxes[i] for i in range(len(boxes)) if i not in used]


def summary(rows):
    n = Counter(r["verdict"] for r in rows)
    return {"cards": len(rows), **{v: n[v] for v in ("right", "wrong", "missed")},
            "right_share": round(n["right"] / len(rows), 4) if rows else None}


def detector(ckpt, yolox, conf):
    import torch

    from eval_detector import decode
    from tablegen.decks import CARDS
    from train_detector import build
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    m = build(yolox)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    m.to(dev).eval()

    def read(img):
        h, w = img.shape[:2]
        pad = np.full((-(-h // 32) * 32, -(-w // 32) * 32, 3), 114, np.uint8)
        pad[:h, :w] = img
        with torch.no_grad():
            raw = m(torch.from_numpy(pad.transpose(2, 0, 1)).float()[None].to(dev))[0].float().cpu().numpy()
        return [(CARDS[c], float(s), float(b[0] + b[2]) / 2, float(b[1] + b[3]) / 2)
                for b, s, c in zip(*decode(raw, conf)) if c < 52]
    return read


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--labels", required=True, nargs="+", type=Path)
    ap.add_argument("--yolox", default="vendor/YOLOX")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sheet")
    a = ap.parse_args()
    labels = {k: v for f in a.labels for k, v in json.loads(f.read_text()).items() if v["cards"]}
    scale, read = factors(labels), detector(a.ckpt, a.yolox, a.conf)
    rows, stray, shots = defaultdict(list), Counter(), defaultdict(list)
    for name, frame in sorted(labels.items()):
        path = a.frames / f"{name}.jpg"
        if not path.is_file():
            continue
        clip, k = clip_of(name), scale[clip_of(name)]
        img = cv2.imread(str(path))
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
        boxes = read(img)
        verdicts, extra = judge(frame["cards"], boxes, k)
        rows[clip] += [{"frame": name, **v} for v in verdicts]
        stray[clip] += len(extra)
        for face, _, x, y in boxes:
            cv2.putText(img, face, (int(x) + 14, int(y)), 0, 0.7, (255, 0, 255), 2, cv2.LINE_AA)
        shots[clip].append(img)
    everything = [r for v in rows.values() for r in v]
    report = {"data": "real stock footage, blind labels", "checkpoint": a.ckpt, "conf": a.conf,
              "all": summary(everything), "from_20_px": summary([r for r in everything if r["px"] >= SMALLEST_PX]),
              "clips": {c: {"scale": round(scale[c], 3), "stray_boxes": stray[c], **summary(v)} for c, v in rows.items()},
              "wrong": [r for r in everything if r["verdict"] == "wrong"],
              "missed": dict(Counter(r["face"] for r in everything if r["verdict"] == "missed").most_common())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("all", "from_20_px", "clips")}))
    if a.sheet:
        picks = [v[i] for v in shots.values() for i in (0, len(v) // 2, -1)]
        cv2.imwrite(a.sheet, np.vstack([np.hstack([cv2.resize(p, (800, 450)) for p in picks[i:i + 3]])
                                        for i in range(0, len(picks), 3)]))


if __name__ == "__main__":
    main()
