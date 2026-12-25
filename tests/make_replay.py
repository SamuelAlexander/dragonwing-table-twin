"""Simple test input for the app: a simulated round over flat drawn frames, with its truth.

    python tests/make_replay.py --out DIR --rounds late_chip_added honest --seed 3

Writes overhead.mp4, side.mp4 and truth.json, with the fields of scripts/tablegen/film.py that the app
reads. film.py makes the better pictures; this one is quick and can block the side view. The hands, cards and chips move as sim.py plans them;
the reads are perfect. This tests the app and its screens, nothing about the models.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/table"), str(ROOT / "scripts/tablegen")]
import render as R  # noqa: E402
import sim  # noqa: E402
from compose import CLASSES  # noqa: E402
from layout import Layout  # noqa: E402

FPS, FELT, LINE = 30, (62, 92, 34), (205, 215, 205)
CARD_INK = {"S": (37, 40, 23), "C": (37, 40, 23), "H": (30, 30, 200), "D": (30, 30, 200)}
CHIP = {"red": (45, 45, 190), "green": (75, 120, 35), "black": (38, 36, 36)}
HAND = (118, 148, 200)
OVERHEAD = R.overhead(900, 650, size=(1920, 1080))
SIDE_AIM = (0, -195, 5 * R.CHIP_H / 2)
SIDE = R.Camera((0, -195 - 1000 * math.cos(math.radians(18)), 1000 * math.sin(math.radians(18))), SIDE_AIM,
                1400, (1280, 720), up=(0, 0, 1))


def homography(cam):
    """Table mm (z = 0) to pixels, for a render.Camera."""
    k = np.array([[cam.f, 0, cam.c[0]], [0, cam.f, cam.c[1]], [0, 0, 1]])
    return k @ np.column_stack([cam.R[:, 0], cam.R[:, 1], -cam.R @ cam.eye])


# ---- the round

def film(cheats, seed, blocked=()):
    """Frames of truth for a few rounds at one table, and when each cheat came into view.

    `blocked`: (spot, from, to) in seconds, when the side camera can't see that spot's bet."""
    rng, layout = random.Random(seed), Layout()
    world, camera = sim.World(layout), sim.Camera(random.Random(seed), sim.NOISE["none"])
    camera.four = False
    visits, planted, riding, t = [], [], {}, 0.5
    for cheat in cheats:
        plan = sim.RoundPlan(rng, layout, t, riding, cheat)
        while not plan.ok:
            plan = sim.RoundPlan(rng, layout, t, riding, cheat)
        visits += plan.visits
        t, riding = plan.end, plan.riding
        if plan.truth:
            planted.append(plan.truth)
    todo, frames, waiting = sorted(visits, key=lambda v: v.act_time), [], list(planted)
    for n in range(int((t + 1.5) * FPS)):
        clock = n / FPS
        while todo and todo[0].act_time <= clock:
            todo.pop(0).act(world)
        hands = [(*v.position(clock), v.radius) for v in visits if v.start <= clock <= v.end]
        if world.watch and sim.in_view(world, hands, camera.four):
            waiting.pop(0)["t_event"] = clock
            world.watch = None
        frames.append(truth_of(camera.look(clock, world, hands), world, hands, clock, blocked))
    return frames, planted


def truth_of(obs, world, hands, clock, blocked):
    boxes = [box(c["face"], c["x"], c["y"], 9, 15) for c in obs["cards"]]
    boxes += [box("back", b["x"], b["y"], sim.CARD_W, sim.CARD_H) for b in obs["backs"]]
    boxes += [box(f"chip_{s['chips'][-1]}", s["x"], s["y"], 39.2, 39.2) for s in obs["stacks"]]
    stacks = [{"x": x, "y": y, "chips": list(chips),
               "visible_side": 1 - any(kind == "bet" and n == spot and a <= clock <= b for spot, a, b in blocked)}
              for (kind, n), (x, y, chips) in world.stacks.items()]
    return {"cards": [{"face": c["face"] if c["up"] else "back", "x": c["x"], "y": c["y"]} for c in world.cards],
            "stacks": stacks, "hands": [{"x": x, "y": y, "r": r} for x, y, r in hands], "boxes": boxes}


def box(name, x, y, w, h):
    u, v = OVERHEAD.project((x, y, 0))
    k = OVERHEAD.f / OVERHEAD.eye[2]
    return [CLASSES.index(name), round(u - w * k / 2, 2), round(v - h * k / 2, 2), round(w * k, 2), round(h * k, 2)]


# ---- the pictures

class Artist:
    """Draws a frame at `scale` of full size. The table is redrawn only when something moved."""

    def __init__(self, scale=1.0):
        self.cam, self.side_cam, self.k = OVERHEAD.scaled(scale), SIDE.scaled(scale), scale * OVERHEAD.f / OVERHEAD.eye[2]
        self.key = None
        self.style = R.ChipStyle(np.random.default_rng(6))

    def px(self, x, y):
        return tuple(int(round(v)) for v in self.cam.project((x, y, 0)))

    def draw(self, truth):
        key = json.dumps([truth["cards"], [(s["x"], s["y"], s["chips"]) for s in truth["stacks"]]])
        if key != self.key:
            self.key, self.table, self.side = key, self.overhead(truth), self.from_side(truth)
        top = self.table.copy()
        for h in truth["hands"]:
            cv2.circle(top, self.px(h["x"], h["y"]), int(h["r"] * self.k), HAND, -1, cv2.LINE_AA)
        return top, self.side

    def overhead(self, truth):
        k = self.k
        img = np.full((self.cam.size[1], self.cam.size[0], 3), FELT, np.uint8)
        for spot in Layout().spots:
            for c in (spot.bet, spot.payout):
                cv2.circle(img, self.px(c.x, c.y), int(c.r * k), LINE, max(1, int(2 * k)), cv2.LINE_AA)
        for c in truth["cards"]:
            a, b = self.px(c["x"] - 31.5, c["y"] + 44), self.px(c["x"] + 31.5, c["y"] - 44)
            cv2.rectangle(img, a, b, (105, 95, 60) if c["face"] == "back" else (240, 244, 242), -1)
            cv2.rectangle(img, a, b, (120, 130, 120), 1, cv2.LINE_AA)
            if c["face"] != "back":
                one = self.index(c["face"])
                h, w = one.shape[:2]
                for part, (i, j) in ((one, (-1, 1)), (one[::-1, ::-1], (1, -1))):
                    u, v = self.px(c["x"] + i * 25, c["y"] + j * 33)
                    img[v - h // 2:v - h // 2 + h, u - w // 2:u - w // 2 + w] = part
        for s in truth["stacks"]:
            u, v = self.px(s["x"], s["y"])
            cv2.circle(img, (u, v), int(19.6 * k), CHIP[s["chips"][-1]], -1, cv2.LINE_AA)
            for a in range(0, 360, 60):
                cv2.ellipse(img, (u, v), (int(17 * k),) * 2, 0, a, a + 25, (235, 238, 236), max(1, int(5 * k)), cv2.LINE_AA)
        return img

    def index(self, face):
        """A corner index: rank over suit, drawn large and shrunk."""
        img, ink = np.full((190, 120, 3), (240, 244, 242), np.uint8), CARD_INK[face[-1]]
        size, thick = (2.4, 9) if face[:-1] == "10" else (3.2, 11)
        (w, _), _ = cv2.getTextSize(face[:-1], cv2.FONT_HERSHEY_SIMPLEX, size, thick)
        cv2.putText(img, face[:-1], (60 - w // 2, 92), cv2.FONT_HERSHEY_SIMPLEX, size, ink, thick, cv2.LINE_AA)
        discs = {"H": [(44, 124), (76, 124)], "S": [(44, 152), (76, 152)], "C": [(60, 122), (42, 150), (78, 150)], "D": []}
        body = {"D": [(60, 106), (88, 146), (60, 186), (32, 146)], "H": [(29, 134), (91, 134), (60, 184)],
                "S": [(30, 143), (60, 104), (90, 143)], "C": [(60, 136), (60, 136), (60, 136)]}
        cv2.fillPoly(img, [np.array(body[face[-1]])], ink, cv2.LINE_AA)
        for c in discs[face[-1]]:
            cv2.circle(img, c, 18, ink, -1, cv2.LINE_AA)
        if face[-1] in "SC":
            cv2.fillPoly(img, [np.array([(56, 145), (64, 145), (74, 186), (46, 186)])], ink, cv2.LINE_AA)
        return cv2.resize(img, (max(2, int(11 * self.k)), max(2, int(18 * self.k))), interpolation=cv2.INTER_AREA)

    def from_side(self, truth):
        scene = R.Scene(self.side_cam, np.random.default_rng(1), None, self.style, 1)
        scene.img[:] = FELT
        for s in sorted(truth["stacks"], key=lambda s: -s["y"]):
            scene.stack(R.Stack(s["x"], s["y"], s["chips"]))
        return np.clip(scene.img, 0, 255).astype(np.uint8)


def write(folder, cheats, seed, scale=1.0, blocked=(), limit_s=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frames, planted = film(cheats, seed, blocked)
    frames = frames[:int(limit_s * FPS)] if limit_s else frames
    artist = Artist(scale)
    out = {name: cv2.VideoWriter(str(folder / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, cam.size)
           for name, cam in (("overhead", artist.cam), ("side", artist.side_cam))}
    for truth in frames:
        top, side = artist.draw(truth)
        out["overhead"].write(top)
        out["side"].write(side)
    for video in out.values():
        video.release()
    for truth in frames:
        truth["boxes"] = [[c, *(v * scale for v in xywh)] for c, *xywh in truth["boxes"]]
    (folder / "truth.json").write_text(json.dumps({
        "data": "drawn", "fps": FPS, "seed": seed, "rounds": cheats, "events": planted,
        "cheat": planted[0] if planted else None, "classes": CLASSES,
        "cameras": {name: {"size": cam.size, "table_mm_to_px": homography(cam).tolist()}
                    for name, cam in (("overhead", artist.cam), ("side", artist.side_cam))},
        "frames": frames}))
    return frames, planted


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", nargs="+", default=["late_chip_added"], choices=["honest", *sim.CHEATS])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, help="stop after this long")
    ap.add_argument("--blocked", nargs=3, type=float, action="append", default=[], metavar=("SPOT", "FROM", "TO"),
                    help="the side camera can't see this spot's bet from, to (seconds)")
    a = ap.parse_args()
    frames, planted = write(a.out, [None if r == "honest" else r for r in a.rounds], a.seed, a.scale, a.blocked, a.seconds)
    print(f"{a.out}: {len(frames)} frames, {len(frames) / FPS:.1f} s, planted {planted}")
