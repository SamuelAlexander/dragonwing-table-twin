"""Score the stack reader on a fixed-camera clip whose truth.json gives the camera and the stacks.

    python scripts/score_clip.py --clip DIR --ckpt runs/stack/last.pth --out r.json [--sheet crops.jpg]
Each stack is cropped as in training: 62 mm of table around the point 8.25 mm above its foot. Only settled
frames count: no hand in the picture and nothing moving. The stacks are the scene script's: spot 2 gains one red chip.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from stack_net import StackNet, decide

KIND = {"red": 1, "green": 2, "black": 3}
NAME = " RGB"
SIZE, WIDTH_MM, MID_MM = 96, 62.0, 8.25


def camera(blender, width, height):
    """Blender's camera (looks down -z, meters) as position in mm, world-to-camera rotation, focal and center px."""
    m = np.array(blender["matrix"])
    return {"eye": m[:3, 3] * 1000, "R": np.stack([m[:3, 0], -m[:3, 1], -m[:3, 2]]),
            "f": blender["lens"] / blender["sensor"] * width, "c": (width / 2, height / 2)}


def crop(img, cam, x, y):
    """x, y: the stack's foot in table mm. The same steps as compose.stack_crop, for a camera that is given."""
    p = cam["R"] @ (np.array([x, y, MID_MM]) - cam["eye"])
    u, v = p[:2] / p[2] * cam["f"] + cam["c"]
    ppm = cam["f"] / np.linalg.norm(p)
    k = int(round(WIDTH_MM * ppm))
    x0, y0 = int(round(u - k / 2)), int(round(v - k / 2))
    pad = cv2.copyMakeBorder(img, k, k, k, k, cv2.BORDER_REPLICATE)
    return cv2.resize(pad[y0 + k:y0 + 2 * k, x0 + k:x0 + 2 * k], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), ppm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--video", type=Path, help="another video of the same scene (default: ref.mp4 in the clip folder)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--before", type=int, default=24, help="frames under this one count as before the late chip")
    ap.add_argument("--after", type=int, default=101, help="frames from this one on count as after it")
    ap.add_argument("--landed", type=int, help="the frame where the late chip is let go: also date the chip")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheet", type=Path)
    a = ap.parse_args()
    truth = json.loads((a.clip / "truth.json").read_text())
    cam = camera(truth["camera"], *truth["size"])
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = StackNet()
    net.load_state_dict(ck["model"])
    net.eval()
    video = a.video or a.clip / "ref.mp4"
    cap, fps = cv2.VideoCapture(str(video)), truth["fps"]
    foot = {"s1": (-350, -195), "s2": (-50, -195)}
    rows, tiles, n = [], [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        phase = "before" if n < a.before else "after" if n >= a.after else "moving"
        for s in truth["frames"][0 if n < a.before else -1]["stacks"]:
            c, ppm = crop(img, cam, *foot[s["id"]])
            with torch.no_grad():
                lab, conf = decide(net(torch.from_numpy(c.transpose(2, 0, 1)).float()[None] / 255))
            want = [KIND[k] for k in s["chips"]] + [0] * (5 - len(s["chips"]))
            rows.append({"n": n, "phase": phase, "stack": s["id"], "want": want, "got": lab[0].tolist(),
                         "conf": round(float(conf[0]), 3), "ppm": round(float(ppm), 2)})
            if n % 12 == 0:
                big = cv2.resize(c, (192, 192), interpolation=cv2.INTER_NEAREST)
                cv2.putText(big, "".join(NAME[q] for q in lab[0].tolist()).strip() + f" {float(conf[0]):.2f}", (4, 18), 0, .55, (255, 255, 255), 1)
                tiles.append(big)
        n += 1
    out = {"video": str(video), "checkpoint": a.ckpt, "level": ck["level"], "frames": n}
    if a.landed is not None:
        want = rows[-1]["want"]
        hit = [r["got"] == want and r["conf"] >= ck["level"] for r in rows if r["stack"] == "s2"]
        first = next((i for i in range(len(hit) - 9) if hit[i] and sum(hit[i:i + 10]) >= 7), None)
        out["late_chip"] = {"truth_frame": a.landed, "read_frame": first, "error_s": None if first is None else round((first - a.landed) / fps, 3)}
    for key in sorted({(r["stack"], r["phase"]) for r in rows if r["phase"] != "moving"}):
        q = [r for r in rows if (r["stack"], r["phase"]) == key]
        sure = [r for r in q if r["conf"] >= ck["level"]]
        right = sum(r["got"] == r["want"] for r in sure)
        votes = Counter("".join(NAME[v] for v in r["got"]).strip() for r in sure)
        out["_".join(key)] = {"frames": len(q), "right": round(right / len(q), 4), "wrong": round((len(sure) - right) / len(q), 4),
                              "not_sure": round(1 - len(sure) / len(q), 4), "right_without_not_sure": round(sum(r["got"] == r["want"] for r in q) / len(q), 4),
                              "want": "".join(NAME[v] for v in q[0]["want"]).strip(), "votes": dict(votes.most_common(4)), "px_per_mm": q[0]["ppm"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(out, indent=1))
    out["reads"] = [[r["n"], r["stack"], "".join(NAME[v] for v in r["got"]).strip(), r["conf"]] for r in rows]
    a.out.write_text(json.dumps(out))
    if a.sheet:
        k = 8
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % k)
        cv2.imwrite(str(a.sheet), np.vstack([np.hstack(tiles[i:i + k]) for i in range(0, len(tiles), k)]))


if __name__ == "__main__":
    main()
