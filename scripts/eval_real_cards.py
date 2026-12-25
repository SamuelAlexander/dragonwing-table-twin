"""Read real card photos: which cards are in the picture, by their corner indices.

Test set: LibreYOLO/poker-cards-cxcvz on Hugging Face (Roboflow 100, CC-BY-4.0), test split, 128
photos of one real deck. Its class names are shifted: a stray class "59" pushed the list by one from
the 10 of diamonds on. TRUE_NAMES undoes that; `--sheet` writes a picture to check it by eye.
Labels are whole cards, so the score is per card: found (its index was read), and wrong (an index
was read that is on no card in the photo).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_detector import decode
from tablegen.decks import CARDS
from train_detector import build

_S = {"D": "D", "H": "H", "S": "S", "T": "C"}
_names = [r + _S[s] for r in ("10", "2", "3", "4", "5") for s in "DHST"] + ["59"] + \
         [r + _S[s] for r in ("6", "7", "8", "9", "A", "J", "K", "Q") for s in "DHST"]
# label i in the files means the name one place later, up to where "59" sits; "59" itself is the 10 of diamonds
TRUE_NAMES = [_names[i + 1] if i < 19 else None if i == 19 else "10D" if i == 20 else _names[i] for i in range(53)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--yolox", default="vendor/YOLOX")
    ap.add_argument("--size", type=int, nargs=2, default=(853, 640), help="undo the set's square stretch")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet")
    a = ap.parse_args()
    files = sorted((Path(a.data) / "test/images").glob("*.jpg"))
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    m = None
    if a.ckpt:
        m = build(a.yolox)
        m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
        m.to(dev).eval()
    cards = found = wrong = 0
    missed, sheet = {}, []
    for f in files:
        rows = [q.split() for q in (Path(a.data) / "test/labels" / (f.stem + ".txt")).read_text().splitlines()]
        truth = {TRUE_NAMES[int(q[0])] for q in rows if q} - {None}
        img = cv2.resize(cv2.imread(str(f)), tuple(a.size), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        read = set()
        if m is not None:
            pad = np.full((-(-h // 32) * 32, -(-w // 32) * 32, 3), 114, np.uint8)
            pad[:h, :w] = img
            with torch.no_grad():
                raw = m(torch.from_numpy(pad.transpose(2, 0, 1)).float()[None].to(dev))[0].float().cpu().numpy()
            box, sc, cls = decode(raw, a.conf)
            for b, c in zip(box, cls):
                if c < 52:
                    read.add(CARDS[c])
                    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 255), 1)
                    cv2.putText(img, CARDS[c], (int(b[0]), int(b[1]) - 2), 0, 0.6, (0, 0, 255), 2)
        cards += len(truth)
        found += len(truth & read)
        wrong += len(read - truth)
        for c in truth - read:
            missed[c] = missed.get(c, 0) + 1
        if a.sheet:
            cv2.putText(img, " ".join(sorted(truth)), (8, h - 12), 0, 0.8, (0, 255, 255), 2)
            sheet.append(cv2.resize(img, (480, 360), interpolation=cv2.INTER_AREA))
    r = {"checkpoint": a.ckpt, "photos": len(files), "size": a.size, "conf": a.conf, "cards": cards,
         "found": round(found / cards, 4), "wrong_reads": wrong, "wrong_per_card": round(wrong / cards, 4),
         "missed": dict(sorted(missed.items(), key=lambda q: -q[1])[:12])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r))
    if a.sheet:
        s = sheet[::max(1, len(sheet) // 16)][:16]
        cv2.imwrite(a.sheet, np.vstack([np.hstack(s[i:i + 4]) for i in range(0, 16, 4)]))


if __name__ == "__main__":
    main()
