"""Read a chip stack from one small crop: up to five slots, bottom to top, each empty, red, green or black.

    train:  python scripts/stack_net.py train --train a.npz [b.npz ...] --val val.npz --out runs/stack
    test:   python scripts/stack_net.py test --ckpt runs/stack/last.pth --npz test.npz [...] --out results/x.json
    export: python scripts/stack_net.py onnx --ckpt runs/stack/last.pth --out runs/stack/stack.onnx
The answer is "not sure" when the weakest slot is under a confidence level, or when a chip floats
above an empty slot. The level is chosen on the validation crops, never on the test crops.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

SLOTS, KINDS, SIDE = 5, 4, 96


class StackNet(nn.Module):
    def __init__(self, w=32):
        super().__init__()

        def b(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.body = nn.Sequential(b(3, w, 1), b(w, w, 2), b(w, 2 * w, 1), b(2 * w, 2 * w, 2), b(2 * w, 4 * w, 1),
                                  b(4 * w, 4 * w, 2), b(4 * w, 4 * w, 1), b(4 * w, 4 * w, 2))
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(4 * w * 6 * 6, SLOTS * KINDS)

    def forward(self, x):                              # x: BGR, 0 to 1, [n, 3, 96, 96]
        return self.head(self.drop(self.body(x).flatten(1))).view(-1, SLOTS, KINDS)


def decide(logits):
    """Labels [n, 5] and a confidence per stack; a floating chip gives confidence 0."""
    p = logits.softmax(-1)
    conf, lab = p.max(-1)
    empty = lab == 0
    floating = (empty[:, :-1] & ~empty[:, 1:]).any(1)
    c = conf.min(1).values
    return lab, torch.where(floating, torch.zeros_like(c), c)


def load(paths):
    z = [np.load(p) for p in paths]
    return (torch.from_numpy(np.concatenate([q["images"] for q in z])).permute(0, 3, 1, 2),
            torch.from_numpy(np.concatenate([q["labels"] for q in z])).long(),
            np.concatenate([q["elev"] for q in z]), np.concatenate([q["ppm"] for q in z]))


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def predict(m, x, dev):
    m.eval()
    return torch.cat([m(x[i:i + 1024].to(dev).float() / 255).float().cpu() for i in range(0, len(x), 1024)])


def score(lab, conf, y, level):
    ok = (lab == y).all(1)
    sure = conf >= level
    n = len(y)
    return {"n": n, "right_no_abstain": round(float(ok.float().mean()), 4),
            "count_right_no_abstain": round(float(((lab > 0).sum(1) == (y > 0).sum(1)).float().mean()), 4),
            "right": round(float((ok & sure).sum()) / n, 4), "wrong": round(float((~ok & sure).sum()) / n, 4),
            "not_sure": round(float((~sure).sum()) / n, 4)}


def pick_level(lab, conf, y, max_wrong=0.005):
    """The lowest confidence level that keeps wrong answers under max_wrong on validation."""
    ok = (lab == y).all(1)
    for lv in np.arange(0.30, 0.9999, 0.005):
        if float((~ok & (conf >= lv)).float().mean()) <= max_wrong:
            return float(round(lv, 3))
    return 0.9999


def train(a):
    dev = device()
    torch.manual_seed(0)
    x, y, *_ = load(a.train)
    vx, vy, *_ = load([a.val])
    m = StackNet().to(dev)
    print(sum(p.numel() for p in m.parameters()), "parameters,", len(x), "crops,", dev, flush=True)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.02)
    bs = 256
    steps, it, t0 = a.epochs * (len(x) // bs), 0, time.time()
    x = x.to(dev)
    y = y.to(dev)
    for ep in range(a.epochs):
        m.train()
        for idx in torch.randperm(len(x), device=dev)[:len(x) // bs * bs].view(-1, bs):
            for g in opt.param_groups:
                g["lr"] = 2e-3 * min(1, (it + 1) / 200) * (0.02 + 0.98 * (1 + math.cos(math.pi * it / steps)) / 2)
            b = x[idx].float() / 255
            if it % 2:                                 # a stack looks the same mirrored left to right
                b = b.flip(3)
            b = b * (0.75 + 0.5 * torch.rand(bs, 1, 1, 1, device=dev)) + 0.08 * (torch.rand(bs, 3, 1, 1, device=dev) - .5)
            loss = nn.functional.cross_entropy(m(b).view(-1, KINDS), y[idx].view(-1), label_smoothing=0.02)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            it += 1
        if ep % 5 == 4 or ep == a.epochs - 1:
            lab, conf = decide(predict(m, vx, dev))
            print(ep + 1, round(float(loss.detach()), 4), score(lab, conf, vy, 0), f"{(time.time() - t0) / 60:.1f} min", flush=True)
    lab, conf = decide(predict(m, vx, dev))
    level = pick_level(lab, conf, vy)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save({"model": m.state_dict(), "level": level}, Path(a.out) / "last.pth")
    print("level", level, "validation", score(lab, conf, vy, level))


def test(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    dev = device()
    m = StackNet()
    m.load_state_dict(ck["model"])
    m.to(dev)
    out = {"checkpoint": a.ckpt, "level": ck["level"], "note": "generated crops, chip styles kept out of training"}
    for p in a.npz:
        x, y, el, ppm = load([p])
        lab, conf = decide(predict(m, x, dev))
        r = {"all": score(lab, conf, y, ck["level"])}
        for n in range(6):
            k = torch.from_numpy(np.asarray((y > 0).sum(1) == n))
            if k.any():
                r[f"chips_{n}"] = score(lab[k], conf[k], y[k], ck["level"])
        out[Path(p).stem] = r
        print(Path(p).stem, r["all"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


class WithLevel(nn.Module):
    """The reader for the board: per crop 20 logits and then the level, so the level can't get lost."""
    def __init__(self, reader, level):
        super().__init__()
        self.reader, self.level = reader, level

    def forward(self, x):
        logits = self.reader(x).flatten(1)
        return torch.cat([logits, logits[:, :1] * 0 + self.level], 1)


def export(a):
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = StackNet()
    m.load_state_dict(ck["model"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(WithLevel(m, ck["level"]).eval(), torch.rand(2, 3, SIDE, SIDE), a.out, dynamo=False, opset_version=13,
                      input_names=["crops"], output_names=["answers"], dynamic_axes={"crops": {0: "n"}, "answers": {0: "n"}})
    print(f"{a.out}: level {ck['level']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "test", "onnx"])
    ap.add_argument("--train", nargs="+")
    ap.add_argument("--val")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--npz", nargs="+")
    a = ap.parse_args()
    {"train": train, "test": test, "onnx": export}[a.what](a)
