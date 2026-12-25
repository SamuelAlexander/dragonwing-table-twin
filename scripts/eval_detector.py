"""Score the detector per visible corner index: right, wrong or missed, at a fixed scale.

An index counts as right when the best box on it (score at least --conf, IoU at least 0.3, after
suppression across classes) names its class. "wrong" names another card, "missed" names nothing.

    python scripts/eval_detector.py --ckpt runs/s/last.pth --data DIR --ann test.json --width 1920 --out r.json
--width resizes the image to that width first, so one set of views tests several resolutions.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from train_detector import NC, build


def iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    i = wh[..., 0] * wh[..., 1]
    s = [(q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1]) for q in (a, b)]
    return i / (s[0][:, None] + s[1][None] - i + 1e-9)


def nms(box, score, thr):
    keep, order = [], np.argsort(-score)
    while len(order):
        keep.append(order[0])
        order = order[1:][iou(box[order[:1]], box[order[1:]])[0] < thr]
    return np.array(keep, int)


def decode(raw, conf):
    """YOLOX output [n, 5 + classes] to boxes xyxy, scores, classes, suppressed across classes."""
    s = raw[:, 5:] * raw[:, 4:5]
    cls, sc = s.argmax(1), s.max(1)
    k = sc >= conf
    b, cls, sc = raw[k, :4], cls[k], sc[k]
    b = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    out = []
    for grp in (cls < 52, cls >= 52):
        idx = np.nonzero(grp)[0]
        out.append(idx[nms(b[idx], sc[idx], 0.5)] if len(idx) else idx)
    k = np.concatenate(out)
    return b[k], sc[k], cls[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ann", default="test.json")
    ap.add_argument("--yolox", default="vendor/YOLOX")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    m = build(a.yolox)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    m.to(dev).eval()
    j = json.loads((Path(a.data) / a.ann).read_text())
    gt = {i["id"]: [] for i in j["images"]}
    for q in j["annotations"]:
        gt[q["image_id"]].append(q)
    images = j["images"][:a.limit or None]
    n = {"index": [0, 0, 0], "back": [0, 0, 0], "chip": [0, 0, 0]}
    extra, confusions, small = 0, {}, []
    for im in images:
        img = cv2.imread(str(Path(a.data) / "images" / im["file_name"]))
        k = a.width / img.shape[1]
        if k != 1:
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        pad = np.full((-(-h // 32) * 32, -(-w // 32) * 32, 3), 114, np.uint8)
        pad[:h, :w] = img
        with torch.no_grad():
            raw = m(torch.from_numpy(pad.transpose(2, 0, 1)).float()[None].to(dev))[0].float().cpu().numpy()
        box, sc, cls = decode(raw, a.conf)
        g = gt[im["id"]]
        gb = np.array([[q["bbox"][0], q["bbox"][1], q["bbox"][0] + q["bbox"][2], q["bbox"][1] + q["bbox"][3]]
                       for q in g], np.float32).reshape(-1, 4) * k
        gc = np.array([q["category_id"] - 1 for q in g], int)
        ov = iou(gb, box) if len(gb) and len(box) else np.zeros((len(gb), len(box)))
        for i, c in enumerate(gc):
            kind = "index" if c < 52 else "back" if c == 52 else "chip"
            same = (cls < 52) if c < 52 else (cls == 52) if c == 52 else (cls > 52)
            cand = np.nonzero((ov[i] >= 0.3) & same)[0]
            if not len(cand):
                n[kind][2] += 1
                continue
            p = cls[cand[np.argmax(sc[cand])]]
            n[kind][0 if p == c else 1] += 1
            if p != c:
                key = f"{j['categories'][c]['name']}>{j['categories'][p]['name']}"
                confusions[key] = confusions.get(key, 0) + 1
        # a box on nothing: no labeled object of any kind under it (partly covered indices are not labeled)
        extra += int(((ov.max(0) if len(gb) else np.zeros(len(box))) < 0.1).sum())
        small += [min(q["bbox"][2:]) * k for q in g if q["category_id"] <= 52]
    r = {"checkpoint": a.ckpt, "data": a.data, "ann": a.ann, "width": a.width, "conf": a.conf, "images": len(images),
         "unlabeled_boxes": extra, "median_index_short_side_px": round(float(np.median(small)), 1) if small else None,
         "confusions": dict(sorted(confusions.items(), key=lambda q: -q[1])[:15])}
    for kind, (ok, bad, miss) in n.items():
        t = max(1, ok + bad + miss)
        r[kind] = {"n": ok + bad + miss, "right": round(ok / t, 4), "wrong": round(bad / t, 4), "missed": round(miss / t, 4)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r))


if __name__ == "__main__":
    main()
