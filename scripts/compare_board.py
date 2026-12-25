"""Gate 2: the board's boxes against the float model's boxes on the same video frames.

    python scripts/compare_board.py --video clip.mp4 --board clip.jsonl --ckpt last.pth --out results/gate2.json
A float box (score 0.4 and up) is matched when the board has a box of the same class at IoU 0.5.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "tablegen"))
from compose import CLASSES  # noqa: E402
from eval_detector import decode, iou  # noqa: E402
from train_detector import build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--board", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--yolox", default="vendor/YOLOX")
    ap.add_argument("--size", type=int, nargs=2, default=(1088, 1920), help="height width of the model input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", help="write frame 0 with the board's boxes here")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    m = build(a.yolox)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    m.to(dev).eval()
    rows = [json.loads(q) for q in open(a.board)]
    cap = cv2.VideoCapture(a.video)
    h, w = a.size
    total = hit = place = n = 0
    ds, most, miss = [], 0, {}
    while True:
        ok, img = cap.read()
        if not ok:
            break
        fh, fw = img.shape[:2]
        k = min(w / fw, h / fh)
        r = cv2.resize(img, (int(fw * k), int(fh * k)), interpolation=cv2.INTER_AREA) if k != 1 else img
        pad = np.zeros((h, w, 3), np.uint8)                # IMSDK pads with black
        pad[:r.shape[0], :r.shape[1]] = r[:h, :w]
        with torch.no_grad():
            raw = m(torch.from_numpy(pad.transpose(2, 0, 1)).float()[None].to(dev))[0].float().cpu().numpy()
        box, sc, cls = decode(raw, 0.4)
        box = box / k
        b = rows[n]["boxes"] if n < len(rows) else []
        most = max(most, len(b))
        bb = np.array([[q[2] * fw, q[3] * fh, (q[2] + q[4]) * fw, (q[3] + q[5]) * fh] for q in b],
                      np.float32).reshape(-1, 4)
        bc = np.array([CLASSES.index(q[0]) for q in b], int)
        bs = np.array([q[1] / 100 for q in b])
        ov = iou(box, bb) if len(box) and len(bb) else np.zeros((len(box), len(bb)))
        for i, c in enumerate(cls):
            total += 1
            near = ov[i] >= 0.5
            place += bool(near.any())
            same = near & (bc == c)
            if same.any():
                hit += 1
                ds.append(float(bs[same].max() - sc[i]))
            else:
                miss[CLASSES[c]] = miss.get(CLASSES[c], 0) + 1
        if n == 0 and a.sheet:
            for (x0, y0, x1, y1), q in zip(bb, b):
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (255, 158, 30), 2)
                cv2.putText(img, f"{q[0]} {q[1]:.0f}", (int(x0), int(y0) - 4), 0, 0.6, (255, 255, 255), 2)
            cv2.imwrite(a.sheet, img)
        n += 1
    r = {"video": a.video, "board": a.board, "checkpoint": a.ckpt, "frames": n, "board_frames": len(rows),
         "float_boxes": total, "matched_same_class": round(hit / max(total, 1), 4),
         "matched_any_class": round(place / max(total, 1), 4), "most_board_boxes_in_a_frame": most,
         "mean_score_change": round(float(np.mean(ds)), 4) if ds else None,
         "missed_classes": dict(sorted(miss.items(), key=lambda q: -q[1])[:12])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r))


if __name__ == "__main__":
    main()
