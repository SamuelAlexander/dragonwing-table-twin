"""Fine-tune YOLOX-s on the generated table tiles (56 classes), from the COCO weights.

Images are BGR 0-255 like YOLOX's own training; the export swaps the channels once. No mirror
flips: a mirrored index is a different sign. Quarter turns are safe and free.

    python scripts/train_detector.py --data DIR --yolox vendor/YOLOX --weights yolox_s.pth --out runs/s

After every epoch OUT gets last.pth (the averaged weights, for use) and resume.pth (everything the training needs). If
resume.pth is there at the start, the run goes on after its last whole epoch: a lost cloud machine costs one epoch.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

NC = 56


def build(yolox_dir, nc=NC, depth=0.33, width=0.50):
    sys.path.insert(0, str(yolox_dir))
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead
    ch = [256, 512, 1024]
    m = YOLOX(YOLOPAFPN(depth, width, in_channels=ch), YOLOXHead(nc, width, in_channels=ch))
    for x in m.modules():
        if isinstance(x, torch.nn.BatchNorm2d):
            x.eps, x.momentum = 1e-3, 0.03
    m.head.initialize_biases(1e-2)
    return m


def load_coco_weights(m, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    own = m.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    m.load_state_dict(keep, strict=False)
    return len(keep), len(own)


class Tiles(Dataset):
    def __init__(self, root, ann, train=True, max_boxes=60):
        self.root, self.train, self.max = Path(root) / "images", train, max_boxes
        j = json.loads((Path(root) / ann).read_text())
        self.items = [(i["file_name"], []) for i in j["images"]]
        pos = {i["id"]: k for k, i in enumerate(j["images"])}
        for a in j["annotations"]:
            self.items[pos[a["image_id"]]][1].append([a["category_id"] - 1, *a["bbox"]])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, boxes = self.items[i]
        img = cv2.imread(str(self.root / name))
        b = np.array(boxes, np.float32).reshape(-1, 5)
        if self.train:
            n = img.shape[0]
            for _ in range(np.random.randint(4)):            # quarter turn clockwise
                img = np.rot90(img, -1)
                b = np.stack([b[:, 0], n - b[:, 2] - b[:, 4], b[:, 1], b[:, 4], b[:, 3]], 1)
            k = np.random.uniform(0.8, 1.2, 3).astype(np.float32) * np.random.uniform(0.7, 1.3)
            img = np.clip(img.astype(np.float32) * k + np.random.uniform(-15, 15), 0, 255)
        t = np.zeros((self.max, 5), np.float32)
        b = b[:self.max]
        t[:len(b), 0] = b[:, 0]
        t[:len(b), 1] = b[:, 1] + b[:, 3] / 2
        t[:len(b), 2] = b[:, 2] + b[:, 4] / 2
        t[:len(b), 3:] = b[:, 3:]
        return torch.from_numpy(np.ascontiguousarray(img, np.float32).transpose(2, 0, 1)), torch.from_numpy(t)


def save(state, path):
    """Whole or not at all, so that a copy fetched in the middle of a save is never half a file."""
    torch.save(state, f"{path}.part")
    os.replace(f"{path}.part", path)


def seed_worker(i):
    np.random.seed((torch.initial_seed() + i) % 2 ** 32)
    cv2.setNumThreads(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--yolox", default="vendor/YOLOX")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    m = build(a.yolox)
    print("weights kept", load_coco_weights(m, a.weights))
    m.to(dev).train()
    decay, plain = [], []
    for n, p in m.named_parameters():
        (plain if p.ndim < 2 else decay).append(p)
    opt = torch.optim.SGD([{"params": plain, "weight_decay": 0}, {"params": decay, "weight_decay": 5e-4}],
                          lr=a.lr, momentum=0.9, nesterov=True)
    dl = DataLoader(Tiles(a.data, "train.json"), a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=dev == "cuda", persistent_workers=a.workers > 0, worker_init_fn=seed_worker)
    ema = copy.deepcopy(m).eval()
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps, it, first, before = a.epochs * len(dl), 0, 0, 0.0
    if (out / "resume.pth").exists():
        r = torch.load(out / "resume.pth", map_location="cpu", weights_only=False)
        if r["steps"] != steps:
            raise SystemExit(f"resume.pth is from a run of {r['steps']} steps, this one has {steps}")
        for what, state in ((m, r["raw"]), (ema, r["model"]), (opt, r["opt"]), (scaler, r["scaler"])):
            what.load_state_dict(state)
        it, first, before, lines = r["step"], r["epoch"], r["min"], r["log"]
        torch.manual_seed(first)                            # not the order of the first epoch again
        print(f"goes on after epoch {first}", flush=True)
    else:
        lines = ["epoch,step,loss,lr,min"]
    log = open(out / "train.csv", "w")
    print("\n".join(lines), file=log, flush=True)
    t0 = time.time() - 60 * before
    for ep in range(first, a.epochs):
        run = []
        for img, tgt in dl:
            lr = a.lr * min(1, (it + 1) / 300) * (0.03 + 0.97 * (1 + math.cos(math.pi * it / steps)) / 2)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", enabled=amp):
                loss = m(img.to(dev, non_blocking=True), tgt.to(dev, non_blocking=True))["total_loss"]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 20)
            scaler.step(opt)
            scaler.update()
            it += 1
            d = 0.9998 * (1 - math.exp(-it / 1000))
            with torch.no_grad():
                for e, v in zip(ema.state_dict().values(), m.state_dict().values()):
                    if e.dtype.is_floating_point:
                        e.mul_(d).add_(v.detach(), alpha=1 - d)
                    else:
                        e.copy_(v)
            run.append(float(loss.detach()))
        line = f"{ep + 1},{it},{np.mean(run):.3f},{lr:.5f},{(time.time() - t0) / 60:.1f}"
        print(line, flush=True)
        print(line, file=log, flush=True)
        lines.append(line)
        save({"model": ema.state_dict(), "nc": NC, "epoch": ep + 1}, out / "last.pth")
        save({"model": ema.state_dict(), "raw": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "steps": steps,
              "step": it, "epoch": ep + 1, "min": (time.time() - t0) / 60, "log": lines}, out / "resume.pth")


if __name__ == "__main__":
    main()
