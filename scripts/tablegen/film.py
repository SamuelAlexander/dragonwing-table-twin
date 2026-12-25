"""Simulated blackjack rounds as video, with exact truth. RENDERED test material: never train on it.

    one clip:   python scripts/tablegen/film.py clip --decks DIR --out DIR --seed 23 --cheat none
    a test set: python scripts/tablegen/film.py set --decks DIR --out DIR --n 30 --jobs 8
    the ledger on the truth of finished clips, and stills of them:
                python scripts/tablegen/film.py check DIR [DIR ...]
                python scripts/tablegen/film.py sheet CLIP_DIR --out sheet.jpg

The round, its timing and its cheat come from scripts/table/sim.py, without its noise. A clip folder
holds overhead.mp4 (1920x1080), side.mp4 (1280x720) and truth.json. Only test decks
and chip styles that training never sees are used. Units are table mm: x right, y away from the players, z up.

What the camera sees is a pure function of the time: any frame can be drawn alone, and it comes out
the same. Things at rest live in a cached picture; a frame redraws only the hands and what they move.
"""
import argparse
import json
import math
import random
import resource
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "table"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
import compose as C  # noqa: E402
import decks as D  # noqa: E402
import render as R  # noqa: E402
import sim  # noqa: E402
from layout import Layout  # noqa: E402
from ledger import ALERTS, Ledger  # noqa: E402

FPS = sim.FPS
SS = 1.5                            # pictures are drawn this much larger, then shrunk
TAIL = 1.5                          # seconds filmed after the last hand has left
NEAR = 80.0                         # nothing closer to a camera than this is drawn, mm
HELD_OUT = ("knoll", "spatz", "test")   # decks whose letters training never sees
SEEN = 0.5                          # a stack counts as seen from above from this share up
SEEN_SIDE = 0.6                     # and its chips can be read from the side from this share up
LABEL = "rendered"
TABLE = (480.0, 285.0)              # half the felt's size, mm


def ease(u):
    """0 to 1 with no jerk at either end."""
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10 + u * (6 * u - 15))


# ---- the two cameras

def overhead_camera(look):
    return R.overhead(900, 700, tilt=look["tilt"], roll=look["roll"])


def side_camera():
    """Low on the players' side, 15 degrees up, aimed at the line through the bet circles."""
    e, dist, aim = math.radians(15), 1100.0, np.array([0.0, -195.0, 6.0])
    return R.Camera(aim + dist * np.array([0, -math.cos(e), math.sin(e)]), aim, 1.53 * dist, (1280, 720), up=(0, 0, 1))


def homography(cam):
    """3x3: table mm (x, y, 1) at z = 0 to pixels."""
    K = np.array([[cam.f, 0, cam.c[0]], [0, cam.f, cam.c[1]], [0, 0, 1.0]])
    H = K @ np.column_stack([cam.R[:, 0], cam.R[:, 1], -cam.R @ cam.eye])
    return H / H[2, 2]


def camera_dict(cam):
    return {"size": list(cam.size), "K": [[cam.f, 0, cam.c[0]], [0, cam.f, cam.c[1]], [0, 0, 1]],
            "R_table_to_camera": cam.R.tolist(), "t_mm": (-cam.R @ cam.eye).tolist(), "eye_mm": cam.eye.tolist(),
            "distortion": [0, 0, 0, 0, 0], "table_mm_to_px": homography(cam).tolist()}


# ---- a hand: balls joined by skin, so it has thickness from every side

def hand_parts(flat):
    """[name, balls (forward, left, up, radius)] with the grip at (0, 0). Farthest from the arm first."""
    parts = []
    for i, long in enumerate((-9, 0, 3, -4)):
        v = 27 - 18 * i
        root = (-12, v, 25 if flat else 38, 10.5)
        if flat:
            mid, tip = (22, v * 1.08, 21, 9.5), (52 + long, v * 1.15, 10, 8.5)
        else:
            mid, tip = (14, v * 0.95, 34, 9.5), (27 + long * 0.6, v * 0.75, 17, 8.5)
        parts += [("finger", [mid, tip]), ("finger", [root, mid])]
    low = 13 if flat else 0                         # a hand on cards lies flatter
    a, b, c = (-58, 34, 34 - low, 12), (-28, 50, 28 - low, 10.5), ((2, 44, 11, 9.5) if flat else (6, 34, 17, 9.5))
    parts += [("finger", [b, c]), ("finger", [a, b])]
    parts.append(("palm", [(-88, 15, 40 - low, 16), (-88, -15, 40 - low, 16), (-14, 28, 38 - low, 12),
                           (-14, -28, 38 - low, 12), (-55, 31, 36 - low, 13), (-55, -29, 36 - low, 13)]))
    parts.append(("palm", [(-88, 0, 42 - low, 25), (-135, 0, 48 - low / 2, 28)]))
    parts.append(("sleeve", [(-122, 0, 48 - low / 2, 34)] + [(-122 - k, 0, 48 - low / 2 + 0.13 * k, 34 + 0.02 * k)
                                                             for k in range(100, 1101, 100)]))
    return parts


HAND = {flat: hand_parts(flat) for flat in (False, True)}


class Move:
    """One reach of one hand: in from outside both pictures, a stay, and out again.

    The stay and the moment of the act are the simulator's. The way in and out is longer than there
    (it starts outside the picture) and eased."""

    LIFT = 30.0

    def __init__(self, visit, layout, rng):
        self.visit, self.target = visit, np.array(visit.target, float)
        self.act = visit.act_time
        self.arrive, self.leave = visit.start + visit.travel, visit.end - visit.travel
        x, y = visit.target
        self.on_chips = layout.zone_of(x, y, "stack") is not None
        self.spot = min(layout.spots, key=lambda s: abs((s.cards.x0 + s.cards.x1) / 2 - x))
        self.who = "dealer" if visit.origin[1] > 0 else f"player{self.spot.number}"
        if self.who == "dealer":                    # from the right side of the picture
            away = np.array([760.0, 310.0]) - self.target
        elif self.on_chips:                         # straight in from the players' edge
            away = np.array([(self.spot.number - 2) * 40 + rng.uniform(-40, 40), -620.0])
        else:                                       # an arm to the cards goes round the bet circles
            side = {1: -1, 3: 1}.get(self.spot.number) or (1 if rng.random() < 0.5 else -1)
            away = np.array([290.0, -320.0]) if side > 0 else np.array([-220.0, -320.0])
        self.away = away / np.linalg.norm(away)
        self.size, self.left = rng.uniform(0.96, 1.06), False
        self.reach = 0.0
        self.begin = self.end = None

    def set_reach(self, cams):
        """How far back the hand must start to be outside every picture."""
        balls = np.concatenate([np.array(b) for n, b in HAND[not self.on_chips] if n != "sleeve"])
        d = 150.0
        while d < 1600:
            p = self.place(balls, self.target + self.away * d, self.LIFT)
            if all(_outside(cam, p) for cam in cams):
                break
            d += 25
        self.reach = d
        travel = min(max(d / 1700, 0.42), 0.65)
        self.begin, self.end = self.arrive - travel, self.leave + travel

    def place(self, balls, at, lift):
        """Balls in hand coordinates to (x, y, z, radius) on the table."""
        f = -self.away
        b = balls * self.size
        v = b[:, 1] * (-1 if self.left else 1)
        return np.column_stack([at[0] + b[:, 0] * f[0] - v * f[1], at[1] + b[:, 0] * f[1] + v * f[0],
                                b[:, 2] + lift, b[:, 3]])

    def nearness(self, t):
        if t < self.arrive:
            return ease((t - self.begin) / (self.arrive - self.begin))
        return ease((self.end - t) / (self.end - self.leave)) if t > self.leave else 1.0

    def offset(self, t):
        """(x, y) from the target, and the lift above the table."""
        s = self.nearness(t)
        return self.away * self.reach * (1 - s), self.LIFT * (1 - ease((s - 0.2) / 0.8))

    def active(self, t):
        return self.begin < t < self.end

    def parts(self, t):
        d, lift = self.offset(t)
        return [(name, self.place(np.array(b, float), self.target + d, lift)) for name, b in HAND[not self.on_chips]]

    def disc(self, t):
        """The circle round the palm and fingers (no arm), as hand landmarks would give it."""
        p = np.concatenate([b[:, :2] for name, b in self.parts(t)[:-2]]).astype(np.float32)
        (x, y), r = cv2.minEnclosingCircle(p)
        return x, y, r

    def arm_discs(self, t, cam):
        """[(x, y, r)] along the wrist and sleeve, where a camera sees them against the table (z = 0).

        They sit 0.7 of a radius apart, so the notches between them are about 2 mm deep."""
        back, out = np.linalg.inv(homography(cam)), []
        for _, b in self.parts(t)[-2:]:
            along = np.append(0, np.cumsum(np.linalg.norm(np.diff(b[:, :3], axis=0), axis=1)))
            at = np.linspace(0, along[-1], int(math.ceil(along[-1] / (0.7 * b[:, 3].min()))) + 1)
            balls = np.column_stack([np.interp(at, along, b[:, k]) for k in range(4)])
            q = (balls[:, :3] - cam.eye) @ cam.R.T
            px, r = q[:, :2] / q[:, 2:] * cam.f + cam.c, balls[:, 3] * cam.f / q[:, 2]
            for (u, v), k in zip(px, r):
                if -k < u < cam.size[0] + k and -k < v < cam.size[1] + k:
                    c, e = back @ (u, v, 1), back @ (u + k, v, 1)
                    c, e = c[:2] / c[2], e[:2] / e[2]
                    out.append((*c, np.linalg.norm(e - c)))
        return out

    def palm_pose(self):
        """A card hidden along the palm."""
        x, y = self.target + self.away * 42
        rot = math.atan2(-self.away[1], -self.away[0]) - math.pi / 2
        return x, y, (rot + math.pi / 2) % math.pi - math.pi / 2


def _outside(cam, balls):
    q = (balls[:, :3] - cam.eye) @ cam.R.T
    ok = q[:, 2] > NEAR
    if not ok.any():
        return True
    p, r = q[ok, :2] / q[ok, 2:] * cam.f + cam.c, balls[ok, 3] * cam.f / q[ok, 2]
    lo, hi = (p - r[:, None]).min(0), (p + r[:, None]).max(0)
    return hi[0] < 0 or hi[1] < 0 or lo[0] > cam.size[0] or lo[1] > cam.size[1]


# ---- things on the table and how they move

@dataclass
class Thing:
    """A card or a chip. It comes in a hand, may be shifted by hands, and leaves in a hand."""
    uid: int
    kind: str                       # "card" or "chip"
    home: tuple                     # card: zone. chip: ("bet" or "payout", spot)
    index: int                      # card: order dealt. chip: place in the stack
    look: object                    # card: face name. chip: color
    base: tuple                     # (x, y, rotation) when the hand puts it down
    came: Move
    gone: Move = None
    shifts: list = field(default_factory=list)      # (from, to, pose)
    flip: Move = None
    face_up: bool = True
    jitter: tuple = (0, 0, 0)

    def at(self, t):
        """(x, y, rotation, lift, held by which move, shifting?) or None when it is not there."""
        if t <= self.came.begin or self.gone and t >= self.gone.end:
            return None
        x, y, rot = self.base
        shifting = False
        for t0, t1, pose in self.shifts:
            if t <= t0:
                continue
            k = ease((t - t0) / (t1 - t0))
            x, y, rot = (p + (q - p) * k for p, q in zip((x, y, rot), pose))
            shifting = shifting or t < t1
        for move, held in ((self.came, t < self.came.arrive), (self.gone, self.gone and t > self.gone.leave)):
            if held:
                d, lift = move.offset(t)
                return x + d[0], y + d[1], rot, lift * 1.3, move, False       # up between the fingertips
        return x, y, rot, 0.0, None, shifting

    def turn(self, t):
        """Radians left to turn: pi is face down, 0 is face up."""
        if self.flip is None:
            return 0.0 if self.face_up else math.pi
        return math.pi * (1 - ease((t - self.flip.arrive) / (self.flip.leave - self.flip.arrive)))


class Round:
    """One simulated round with every hand and object on a time line."""

    def __init__(self, seed, cheat, cams):
        rng = random.Random(f"film/{seed}/{cheat}")
        self.layout, self.cheat = Layout(), cheat
        while True:
            plan = sim.RoundPlan(rng, self.layout, 0.0, {}, cheat)
            if plan.ok:
                break
        self.plan = plan
        look = random.Random(f"film/{seed}/{cheat}/hands")
        self.moves = [Move(v, self.layout, look) for v in sorted(plan.visits, key=lambda v: v.act_time)]
        for m in self.moves:
            m.set_reach(cams)
        for who in {m.who for m in self.moves}:     # nobody has three hands
            mine = [m for m in self.moves if m.who == who]
            for i, m in enumerate(mine):
                m.left = i % 2 == 1
                if i > 1 and m.begin < mine[i - 2].end:
                    out = mine[i - 2]               # the longer way gets more of the time between them
                    middle = out.leave + (m.arrive - out.leave) * out.reach / (out.reach + m.reach)
                    out.end, m.begin = min(out.end, middle), max(m.begin, middle)
        self.things, self.watch = [], None
        self.follow(look)
        self.end = max(plan.end, *(m.end for m in self.moves)) + TAIL
        self.frames = int(math.ceil(self.end * FPS))

    def follow(self, rng):
        """Run the simulator's own acts one by one and turn what changed into motion."""
        world = sim.World(self.layout)
        cards, chips = {}, {}                       # what lies there now
        for m in self.moves:
            before = {c["id"]: dict(c) for c in world.cards}
            stacks = {k: (v[0], v[1], list(v[2])) for k, v in world.stacks.items()}
            m.visit.act(world)
            if world.watch:
                self.watch, world.watch = (m, *world.watch[1:]), None
            after = {c["id"]: c for c in world.cards}
            taken = 0
            for cid, c in after.items():
                old = before.get(cid)
                if old is None:
                    cards[cid] = self.add("card", c["zone"], cid, c["face"], (c["x"], c["y"], rng.gauss(0, 0.012)), m)
                    cards[cid].face_up = c["up"]
                elif old["face"] != c["face"]:      # swapped: one slides under the hand, one out
                    gone, palm = cards[cid], m.palm_pose()
                    gone.gone = m
                    gone.shifts.append((m.act, m.leave, palm))
                    new = cards[cid] = self.add("card", c["zone"], cid, c["face"], palm, m)
                    new.shifts.append((m.arrive, m.act, (c["x"], c["y"], rng.gauss(0, 0.012))))
                elif (old["x"], old["y"]) != (c["x"], c["y"]):
                    cards[cid].shifts.append((m.arrive, m.leave, (c["x"], c["y"], cards[cid].base[2])))
                if old and c["up"] != old["up"]:
                    cards[cid].flip = m
            for cid in before:
                if cid not in after:                # gathered into one pile, then carried off
                    x, y = m.target + (-6 + 1.5 * taken, -8 + taken)
                    cards[cid].gone = m
                    cards[cid].shifts.append((m.arrive, m.leave, (x, y, rng.gauss(0, 0.03))))
                    taken += 1
            for key in {*stacks, *world.stacks}:
                x0, y0, old = stacks.get(key, (0, 0, []))
                x1, y1, new = world.stacks.get(key, (x0, y0, []))
                same = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
                here = chips.setdefault(key, [])
                for chip in here[same:]:
                    chip.gone = m
                del here[same:]
                if (x0, y0) != (x1, y1):
                    for chip in here:
                        chip.shifts.append((m.arrive, m.leave, (x1, y1, 0)))
                for i, color in enumerate(new[same:], same):
                    here.append(self.add("chip", key, i, color, (x1, y1, 0), m))
                    here[-1].jitter = (rng.gauss(0, 0.45), rng.gauss(0, 0.45), rng.uniform(0, 2 * math.pi))

    def add(self, *args):
        self.things.append(Thing(len(self.things) + 1, *args))
        return self.things[-1]


# ---- what is drawn: plain records, comparable, so the cache knows what changed

@dataclass(frozen=True)
class CardItem:
    uid: int
    cid: int
    zone: object
    x: float
    y: float
    rot: float
    z: float
    turn: float
    name: str
    held: bool

    @property
    def face(self):
        return D.CARDS.index(self.name) if self.turn < math.pi / 2 else -1

    def corners(self, x0=0.0, y0=0.0, x1=D.CARD_W, y1=D.CARD_H):
        """As render.Card.corners, for a card that may be part-way through its turn."""
        p = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float) - (D.CARD_W / 2, D.CARD_H / 2)
        u = p[:, 0] * abs(math.cos(self.turn))
        tilt = 0.35 * math.sin(self.turn)           # turned low, so the hand hides it
        z = self.z + (D.CARD_W / 2 + p[:, 0] * (1 if self.turn < math.pi / 2 else -1)) * tilt
        c, s = math.cos(self.rot), math.sin(self.rot)
        return np.column_stack([u * c + p[:, 1] * s + self.x, u * s - p[:, 1] * c + self.y, z])

    def solid(self):
        return self.corners()


T64 = np.linspace(0, 2 * np.pi, 64, endpoint=False)
RING = np.stack([np.cos(T64), np.sin(T64)], 1) * R.CHIP_R


@dataclass(frozen=True)
class StackItem:
    uid: int
    home: tuple
    x: float
    y: float
    z: float
    chips: tuple
    jitter: tuple
    held: bool

    @property
    def top(self):
        return self.z + len(self.chips) * R.CHIP_H

    def ring(self, z):
        return np.column_stack([RING + (self.x, self.y), np.full(64, z)])

    def solid(self):
        return np.concatenate([self.ring(self.z), self.ring(self.top)])


@dataclass
class HandItem:
    uid: int
    move: Move
    parts: list


HANDS = 1000                                        # uids of hands start here


def items_at(rnd, t):
    """(cards, stacks, hands, which cards and stacks lie still) at time t."""
    cards, groups, busy = [], {}, set()
    for th in rnd.things:
        p = th.at(t)
        if p is None:
            continue
        x, y, rot, lift, held, shifting = p
        if th.kind == "card":
            turn = th.turn(t)
            cards.append((th, CardItem(th.uid, th.index, th.home, round(x, 3), round(y, 3), round(rot, 5), round(lift, 3),
                                       round(turn, 5), th.look, held is not None), held))
            if held is None and (shifting or 0 < turn < math.pi):
                busy.add(th.home)
        else:
            groups.setdefault((th.home, id(held) if held else 0), []).append((th, x, y, lift, held, shifting))
    cards.sort(key=lambda c: (c[0].index, -c[0].uid if c[2] else c[0].uid))
    stacks, still = [], set()
    for (home, _), g in groups.items():
        g.sort(key=lambda c: c[0].index)
        th, x, y, lift, held, shifting = g[0]
        s = StackItem(th.uid, home, round(x, 3), round(y, 3), round(lift + th.index * R.CHIP_H, 3),
                      tuple(c[0].look for c in g), tuple(c[0].jitter for c in g), held is not None)
        stacks.append((s, held))
        if held is None and not any(c[5] for c in g):
            still.add(s)
    still |= {c for th, c, held in cards if held is None and th.home not in busy}
    hands = [HandItem(HANDS + i, m, m.parts(t)) for i, m in enumerate(rnd.moves) if m.active(t)]
    return [(c, held) for _, c, held in cards], stacks, hands, still


# ---- one camera's picture

class _Even:
    """Stands in for the renderer's random numbers, which would change from frame to frame."""
    def uniform(self, a, b):
        return b

    def random(self):
        return 1.0


class _Pen(R.Scene):
    """The still renderer's cards and chips, drawn into any window. Shadows are done by View."""

    def __init__(self, deck, style, light, ambient):
        self.deck, self.style, self.light, self.ambient = deck, style, light, ambient
        self.rng = _Even()

    def _shadow(self, polys, height):
        pass

    def aim(self, cam, img, z=0.0):
        self.cam, self.img = cam, img
        self.ids = np.zeros(img.shape[:2], np.uint16)
        if z:                                       # a raised thing: lower the eye instead
            self.cam = cam.window(0, 0, *cam.size)
            self.cam.eye = cam.eye - (0, 0, z)


def _hull(cam, balls, k=1.0, up=0.0):
    """Outline in pixels of balls joined together. k shrinks it; up shifts it toward the light."""
    q = (balls[:, :3] - cam.eye) @ cam.R.T
    keep = q[:, 2] > NEAR
    if not keep.any():
        return None
    q, r = q[keep], balls[keep, 3]
    p, r = q[:, :2] / q[:, 2:] * cam.f + cam.c, r * cam.f / q[:, 2]
    a = T64[::4]
    pts = (p[:, None] + r[:, None, None] * (np.stack([np.cos(a), np.sin(a)], 1) * k + (0, -up))).reshape(-1, 2)
    return cv2.convexHull(pts.astype(np.float32))[:, 0]


def _rect(pts, pad=0.0):
    lo, hi = np.min(pts, 0) - pad, np.max(pts, 0) + pad
    return [math.floor(lo[0]), math.floor(lo[1]), math.ceil(hi[0]) + 1, math.ceil(hi[1]) + 1]


def _join(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _meet(a, b):
    r = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    return r if r[2] > r[0] and r[3] > r[1] else None


class View:
    """A fixed camera over the table, with everything at rest kept drawn."""

    def __init__(self, cam, look, deck, style, rng, side, pictures=True):
        self.cam0, self.cam, self.side, self.pictures = cam, cam.scaled(SS), side, pictures
        self.light, self.shadow_k, self.look = look["light"], look["shadow"], look
        self.size = cam.size
        self.full = [0, 0, *self.cam.size]
        self.still = frozenset()
        self.ids = np.zeros(cam.size[::-1], np.uint16)      # settled things only, camera pixels
        if not pictures:
            return
        self.pen = _Pen(self.bake(deck, look), style, look["light"], look["ambient"])
        w, h = cam.size
        gx, gy = np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        d = rng.uniform(-0.12, 0.12, 2)
        fall = 1 + gx * d[0] + gy * d[1] - rng.uniform(0.02, 0.12) * (gx ** 2 + gy ** 2)
        self.fall = (fall[..., None] * np.float32(look["warm"] * rng.uniform(0.88, 1.12))).astype(np.float32)
        self.gamma = (255 * (np.arange(256) / 255) ** rng.uniform(0.9, 1.1)).round().astype(np.uint8)
        self.blur, noise = rng.uniform(0.4, 0.75), rng.uniform(1.5, 3.0)
        # one large sheet of sensor noise; every frame uses another part of it
        nh, nw = h + 256, w + 256
        grain = rng.normal(0, noise, (nh, nw, 1)).astype(np.float32) + cv2.resize(
            rng.normal(0, noise * 0.4, (nh // 2, nw // 2, 3)).astype(np.float32), (nw, nh), interpolation=cv2.INTER_NEAREST)
        self.grain = np.clip(np.round(grain), -100, 100).astype(np.int8)
        self.felt = self.make_felt(look, rng)
        self.settled = self.felt.copy()
        self.clean = np.empty((h, w, 3), np.uint8)
        self.develop(self.settled, [0, 0], [0, 0, w, h], self.clean)

    # -- fixed for the clip

    def bake(self, deck, look):
        """The deck with each card's own tint and sheen printed in, so they stay with the card."""
        h, w = deck["faces"].shape[1:3]
        gx, gy = np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        faces = {}
        for name in look["cards"]:
            i = D.CARDS.index(name) if name != "back" else -1
            tint, d, sheen = look["cards"][name]
            tex = (deck["back"] if i < 0 else deck["faces"][i]).astype(np.float32) * tint
            tex += np.clip(1 - np.abs(gx * d[0] + gy * d[1] + d[2]) * 2, 0, 1)[..., None] * sheen
            if self.side:                           # seen flat: smooth along the squeezed direction
                tex = cv2.GaussianBlur(tex, (0, 0), sigmaX=0.8, sigmaY=3.5)
            faces[i] = np.clip(tex, 0, 255).astype(np.uint8)
        return {"faces": faces, "back": faces[-1], "alpha": deck["alpha"]}

    def make_felt(self, look, rng):
        w, h = self.cam.size
        fine = cv2.GaussianBlur(rng.normal(0, 1, (h // 2 + 1, w // 2 + 1)).astype(np.float32), (0, 0), 0.8)
        cloth = 1 + cv2.resize(fine, (w, h)) * look["weave"] / 100
        cloth += cv2.resize(rng.normal(0, 1, (7, 12)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * 0.03
        g = np.empty((h, w, 3), np.float32)
        g[:] = np.float32(look["felt"])
        lay = Layout()
        a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        for s in lay.spots:
            for circle in (s.bet, s.payout):
                edge = [np.stack([circle.x + r * np.cos(a), circle.y + r * np.sin(a), 0 * a], 1)
                        for r in (circle.r, circle.r - look["line_mm"])]
                pts = [np.round(self.cam.project(e) * R.ONE).astype(np.int32) for e in edge]
                cv2.fillPoly(g, pts, look["line"].tolist(), cv2.LINE_AA, R.SHIFT)
        g *= cloth[..., None]
        if self.side:                               # the table ends: a rail, and a dark room behind it
            room = np.empty((h, w, 3), np.float32)
            room[:] = np.float32((34, 31, 29))
            room *= (1 + 0.25 * cv2.resize(rng.normal(0, 1, (4, 6)).astype(np.float32), (w, h),
                                           interpolation=cv2.INTER_CUBIC))[..., None]
            x, y = TABLE
            def quad(x, y, z=0.0):
                return self.cam.project([(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)])
            front = self.cam.project([(-x - 28, -y - 28, 0), (x + 28, -y - 28, 0), (x + 28, -y - 28, -45),
                                      (-x - 28, -y - 28, -45)])
            R._poly(room, front, (22, 28, 40))
            R._poly(room, quad(x + 28, y + 28), (38, 52, 78))
            m = np.zeros((h, w), np.float32)
            R._poly(m, quad(x, y), 1.0)
            g = room + (g - room) * m[..., None]
        return np.clip(g, 0, 255).astype(np.uint8)

    # -- drawing

    def shadow(self, img, at, polys, height):
        """Darken what lies under outlines (table mm) held at a height (mm)."""
        px = [self.cam.project(np.column_stack([p, np.zeros(len(p))])) - at for p in polys]
        allp = np.concatenate(px)
        mid = np.append(np.concatenate(polys).mean(0), 0.0)
        o, ex, ey = self.cam.project([mid, mid + (1, 0, 0), mid + (0, 1, 0)])
        soft = 0.3 * height + 0.4                                   # mm
        sx, sy = max(0.7, soft * np.linalg.norm(ex - o)), max(0.7, soft * np.linalg.norm(ey - o))
        r = _rect(allp)
        r = _meet([r[0] - int(3 * sx), r[1] - int(3 * sy), r[2] + int(3 * sx), r[3] + int(3 * sy)],
                  [0, 0, img.shape[1], img.shape[0]])
        if r is None:
            return
        q = 1 if min(sx, sy) < 3 else 2 if min(sx, sy) < 8 else 6   # soft shadows are drawn small
        x0, y0, x1, y1 = r
        m = np.zeros(((y1 - y0) // q + 1, (x1 - x0) // q + 1), np.float32)
        for p in px:
            R._poly(m, (p - (x0, y0)) / q, 1.0)
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=sx / q, sigmaY=sy / q)
        if q > 1:
            m = cv2.resize(m, (x1 - x0, y1 - y0))
        m = 1 - self.shadow_k * m[:y1 - y0, :x1 - x0]
        roi = img[y0:y1, x0:x1]
        roi[:] = cv2.multiply(roi, cv2.merge([m, m, m]), dtype=cv2.CV_8U)

    def drop(self, xy, height):
        """Where the lamp puts the shadow of a point at this height."""
        return np.asarray(xy) - self.light[:2] / self.light[2] * np.reshape(height, (-1, 1))

    def shadows_of(self, item):
        """[(outlines, height)], only the parts that fall on the table."""
        x, y = TABLE[0] + 28, TABLE[1] + 28
        table = np.float32([(-x, -y), (x, -y), (x, y), (-x, y)])
        out = []
        for polys, height in self._shadows(item):
            cut = [cv2.intersectConvexConvex(cv2.convexHull(p.astype(np.float32)), table)[1] for p in polys]
            cut = [c[:, 0].astype(float) for c in cut if c is not None and len(c) > 2]
            if cut:
                out.append((cut, height))
        return out

    def _shadows(self, item):
        if isinstance(item, CardItem):
            c = item.corners()
            return [([self.drop(c[:, :2], c[:, 2] + 0.6)], 0.8 + item.z)]
        if isinstance(item, StackItem):
            ring = RING + (item.x, item.y)
            near = [([ring], 0.6)] if not item.z else []
            return near + [([cv2.convexHull(np.concatenate([self.drop(ring, item.z), self.drop(ring, item.top)])
                                            .astype(np.float32))[:, 0]], item.top * 0.6)]
        out = []
        a = T64[::4]
        circle = np.stack([np.cos(a), np.sin(a)], 1)
        for _, b in item.parts:
            pts = self.drop(b[:, :2], b[:, 2])[:, None] + b[:, 3, None, None] * circle
            out.append(cv2.convexHull(pts.reshape(-1, 2).astype(np.float32))[:, 0])
        return [(out, item.parts[0][1][0, 2] + 8)]

    def extent(self, item):
        """The rectangle, in drawing pixels, that an item and its shadow can touch."""
        if isinstance(item, HandItem):
            hulls = [h for h in (_hull(self.cam, b) for _, b in item.parts) if h is not None]
            r = _rect(np.concatenate(hulls), 2) if hulls else None
        else:
            r = _rect(self.cam.project(item.solid()), 4)
        for polys, height in self.shadows_of(item):
            pts = self.cam.project(np.column_stack([np.concatenate(polys), np.zeros(sum(map(len, polys)))]))
            s = _rect(pts, 3 * (0.3 * height + 0.4) * self.cam.f / 600 + 3)
            r = _join(r, s) if r else s
        return r

    def draw(self, img, at, item, shadow=True):
        """Draw one item into img, whose top left is pixel `at` of the whole drawing."""
        if shadow:
            for polys, height in self.shadows_of(item):
                self.shadow(img, at, polys, height)
        if isinstance(item, HandItem):
            skin, sleeve = self.look["people"][item.move.who]
            for name, b in item.parts:
                col = sleeve if name == "sleeve" else skin
                for k, up, shade in ((1.0, 0.0, 0.66), (0.9, 0.06, 0.78), (0.76, 0.14, 0.88), (0.58, 0.22, 0.96), (0.36, 0.30, 1.03)):
                    h = _hull(self.cam, b, k, up)
                    if h is not None:
                        R._poly(img, h - at, np.clip(col * shade, 0, 255).tolist())
            return
        r = _meet(_rect(self.cam.project(item.solid()) - at, 4), [0, 0, img.shape[1], img.shape[0]])
        if r is None:
            return
        x0, y0, x1, y1 = r
        part = img[y0:y1, x0:x1].astype(np.float32)
        window = self.cam.window(at[0] + x0, at[1] + y0, x1 - x0, y1 - y0)
        if isinstance(item, CardItem):
            self.pen.aim(window, part)
            self.pen.card(item)
        else:
            self.pen.aim(window, part, item.z)
            self.pen.stack(R.Stack(item.x, item.y, list(item.chips), 1, list(item.jitter)))
        img[y0:y1, x0:x1] = np.clip(part, 0, 255).astype(np.uint8)

    def draw_ids(self, ids, item):
        """The same shapes as a map of owners, in camera pixels."""
        if isinstance(item, HandItem):
            for _, b in item.parts:
                h = _hull(self.cam0, b)
                if h is not None:
                    R._poly(ids, h, item.uid, aa=False)
        elif isinstance(item, CardItem):
            R._poly(ids, self.cam0.project(item.solid()), item.uid, aa=False)
        else:
            R._poly(ids, cv2.convexHull(self.cam0.project(item.solid()).astype(np.float32))[:, 0], item.uid, aa=False)

    def develop(self, img, at, r, out):
        """Lens and sensor, without noise: camera pixels r of `out` from the drawing `img`."""
        w, h = self.size
        pad = 6                                     # for the lens blur
        p = [max(r[0] - pad, 0), max(r[1] - pad, 0), min(r[2] + pad, w), min(r[3] + pad, h)]
        q = [int(v * SS) for v in p]
        part = cv2.resize(img[q[1] - at[1]:q[3] - at[1], q[0] - at[0]:q[2] - at[0]], (p[2] - p[0], p[3] - p[1]),
                          interpolation=cv2.INTER_LINEAR)   # at 1.5 to 1 nearly the area mean, and 10 times faster
        part = cv2.multiply(part, self.fall[p[1]:p[3], p[0]:p[2]], dtype=cv2.CV_8U)
        part = cv2.LUT(cv2.GaussianBlur(part, (0, 0), self.blur), self.gamma)
        out[r[1]:r[3], r[0]:r[2]] = part[r[1] - p[1]:r[3] - p[1], r[0] - p[0]:r[2] - p[0]]

    def camera_rect(self, r):
        """A drawing rectangle as camera pixels on even edges, or None outside the picture."""
        r = [math.floor(r[0] / SS / 2) * 2, math.floor(r[1] / SS / 2) * 2,
             math.ceil(r[2] / SS / 2) * 2, math.ceil(r[3] / SS / 2) * 2]
        return _meet(r, [0, 0, *self.size])

    def order(self, still):
        """Back to front: cards as dealt, then stacks, the farthest first."""
        cards = sorted((i for i in still if isinstance(i, CardItem)), key=lambda c: (c.cid, c.uid))
        return cards + sorted((i for i in still if isinstance(i, StackItem)),
                              key=lambda s: (-np.hypot(s.x - self.cam.eye[0], s.y - self.cam.eye[1]), s.uid))

    def settle(self, still):
        """Bring the cached picture up to date with what lies still now."""
        if still == self.still:
            return
        changed = still ^ self.still
        self.still = frozenset(still)
        items = self.order(still)
        self.ids[:] = 0
        for i in items:
            self.draw_ids(self.ids, i)
        if not self.pictures:
            return
        extents = {i: self.extent(i) for i in changed | set(still)}
        todo = _merge([c for c in (self.camera_rect(extents[i]) for i in changed) if c])
        for r in todo:
            q = [int(v * SS) for v in r]
            here = [i for i in items if _meet(extents[i], q)]
            c = q                                   # whole items, so a cut edge never alters the drawing
            for i in here:
                c = _join(c, extents[i])
            c = _meet(c, self.full)
            img = self.felt[c[1]:c[3], c[0]:c[2]].copy()
            for i in here:
                self.draw(img, c[:2], i)
            self.settled[q[1]:q[3], q[0]:q[2]] = img[q[1] - c[1]:q[3] - c[1], q[0] - c[0]:q[2] - c[0]]
        for r in todo:                              # the blur reaches a little further
            r = _meet([r[0] - 4, r[1] - 4, r[2] + 4, r[3] + 4], [0, 0, *self.size])
            self.develop(self.settled, [0, 0], r, self.clean)

    def layers(self, cards, stacks, hands):
        """What moves, in drawing order: (item, draw its shadow?)."""
        out = [(c, True) for c, held in cards if c not in self.still and held is None]
        out += [(s, True) for s, held in stacks if s not in self.still and held is None]
        toward = self.cam.R[2]
        for h in sorted(hands, key=lambda h: -(h.move.target @ toward[:2])):
            out += [(c, True) for c, held in cards if held is h.move]
            out += [(s, True) for s, held in stacks if held is h.move]
            out.append((h, True))
            if self.side:                           # stacks between this arm and the camera hide it
                out += [(s, False) for s, held in stacks if held is None and self.before(s, h)]
        return out

    def before(self, s, hand):
        """Is this stack nearer to the camera than the piece of arm it would cover?"""
        balls = np.concatenate([b for _, b in hand.parts])
        q = (balls[:, :3] - self.cam0.eye) @ self.cam0.R.T
        q = q[q[:, 2] > NEAR]
        if not len(q):
            return False
        me = (np.array([s.x, s.y, s.top / 2]) - self.cam0.eye) @ self.cam0.R.T
        near = np.argsort(np.linalg.norm(q[:, :2] / q[:, 2:] - me[:2] / me[2], axis=1))[:3]
        return me[2] < q[near, 2].mean() - 45

    def frame(self, cards, stacks, hands, still):
        """(picture without noise or None, owner map) for one moment."""
        self.settle(still)
        layers = self.layers(cards, stacks, hands)
        ids = self.ids.copy()
        for item, _ in layers:
            self.draw_ids(ids, item)
        if not self.pictures:
            return None, ids
        out = self.clean.copy()
        extents = [self.extent(i) for i, _ in layers]
        for r in _merge([c for c in map(self.camera_rect, (e for e in extents if e)) if c]):
            wide = _meet([r[0] - 6, r[1] - 6, r[2] + 6, r[3] + 6], [0, 0, *self.size])
            q = [int(v * SS) for v in wide]
            img = self.settled[q[1]:q[3], q[0]:q[2]].copy()
            for (item, shadow), e in zip(layers, extents):
                if e and _meet(e, q):
                    self.draw(img, q[:2], item, shadow)
            self.develop(img, q[:2], r, out)
        return out, ids

    def expose(self, clean, seed, i):
        """Sensor noise for frame i: another part of the sheet, turned another way."""
        rng = random.Random(f"{seed}/{i}/{self.side}")
        w, h = self.size
        x, y = rng.randrange(256), rng.randrange(256)
        g = self.grain[y:y + h, x:x + w]
        flip = rng.choice((None, 0, 1, -1))
        return cv2.add(clean, g if flip is None else cv2.flip(g, flip), dtype=cv2.CV_8U)


def _merge(rects):
    """Join rectangles that touch, so nothing is drawn twice."""
    out = []
    for r in rects:
        while True:
            hit = next((o for o in out if _meet(o, r)), None)
            if hit is None:
                break
            out.remove(hit)
            r = _join(r, hit)
        out.append(r)
    return out


def share(cam, ids, poly, uid):
    """Share of an outline's pixels (world mm) that belong to `uid`. Outside the picture counts as hidden."""
    q = poly if poly.shape[1] == 2 else cam.project(poly)
    x0, y0, x1, y1 = _rect(q)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    R._poly(m, q - (x0, y0), 1, aa=False)
    total = int(m.sum())
    r = _meet([x0, y0, x1, y1], [0, 0, ids.shape[1], ids.shape[0]])
    if r is None or not total:
        return 0.0
    own = ids[r[1]:r[3], r[0]:r[2]] == uid
    return float((own & (m[r[1] - y0:r[3] - y0, r[0] - x0:r[2] - x0] > 0)).sum()) / total


# ---- the clip

def make_look(seed, cheat, names):
    """Everything about light, cloth, people and cards that is fixed for one clip."""
    rng = np.random.default_rng([seed, 1 + (list(sim.CHEATS).index(cheat) if cheat else -1), 77])
    a, el = rng.uniform(0, 2 * np.pi), rng.uniform(0.95, 1.4)
    people = {}
    for who in ("dealer", "player1", "player2", "player3"):
        skin = np.array(C.SKINS[rng.integers(len(C.SKINS))], float) * rng.uniform(0.9, 1.1)
        people[who] = (skin, np.array([rng.uniform(25, 60)] * 3) if who == "dealer" else rng.uniform(30, 200, 3))
    return rng, {
        "tilt": tuple(rng.uniform(-25, 25, 2)), "roll": float(rng.normal(0, 0.006)),
        "light": np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)]),
        "shadow": rng.uniform(0.25, 0.5), "ambient": rng.uniform(0.5, 0.75),
        "warm": np.array([rng.uniform(0.88, 1.04), rng.uniform(0.96, 1.02), rng.uniform(0.96, 1.06)]),
        "felt": C.felt_color(rng), "weave": rng.uniform(2, 7), "line_mm": rng.uniform(1.2, 2.4),
        "line": rng.uniform(180, 240) * np.array([rng.uniform(0.75, 1), 1, 1]), "people": people,
        "cards": {n: (rng.uniform(0.94, 1.0), rng.uniform(-1, 1, 3), rng.uniform(5, 30) if rng.random() < 0.35 else 0.0)
                  for n in names}}


class Film:
    """A round seen by both cameras. shot(i) gives frame i: pictures without noise, and the truth."""

    def __init__(self, seed, cheat, deck, pictures=True, deck_name=""):
        assert cheat is None or cheat in sim.CHEATS, cheat
        self.seed, self.cheat, self.deck, self.deck_name = seed, cheat, deck, deck_name
        rng, look = make_look(seed, cheat, [*D.CARDS, "back"])
        self.look = look
        self.over_cam, self.side_cam = overhead_camera(look), side_camera()
        self.round = Round(seed, cheat, (self.over_cam, self.side_cam))
        used = {th.look for th in self.round.things if th.kind == "card"} | {"back"}
        look["cards"] = {n: v for n, v in look["cards"].items() if n in used}
        self.style = R.ChipStyle(rng, held_out=True)
        while self.style.plain:                     # without edge stripes a person can't count black chips
            self.style = R.ChipStyle(rng, held_out=True)
        self.over = View(self.over_cam, look, deck, self.style, rng, False, pictures)
        self.sidev = View(self.side_cam, look, deck, self.style, rng, True, pictures)
        self.frames = self.round.frames

    def shot(self, i):
        t = i / FPS
        state = items_at(self.round, t)
        over, ids = self.over.frame(*state)
        side, side_ids = self.sidev.frame(*state)
        return over, side, self.truth(i, t, state, ids, side_ids)

    def exposed(self, i):
        over, side, truth = self.shot(i)
        key = f"{self.seed}/{self.cheat}"
        return self.over.expose(over, key, i), self.sidev.expose(side, key, i), truth

    # -- truth

    def box(self, cls, pts, vis):
        """[class, x, y, w, h, visible share] by the same rules as compose.labels, or None."""
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        w, h = self.over_cam.size
        a, b, c, d = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if c - a < 3 or d - b < 3 or (c - a) * (d - b) < 0.6 * (x1 - x0) * (y1 - y0):
            return None
        return [cls, *(round(float(v), 2) for v in (a, b, c - a, d - b)), round(vis, 3)]

    def truth(self, i, t, state, ids, side_ids):
        cards, stacks, hands, _ = state
        cam, boxes, out = self.over_cam, [], {"i": i, "t": round(t, 5), "cards": [], "stacks": [], "hands": []}
        for c, held in cards:
            rec = {"id": c.uid, "slot": c.zone, "face": c.name if c.face >= 0 else "back", "x": round(c.x, 1),
                   "y": round(c.y, 1), "z": round(c.z, 1), "rot": round(c.rot, 4), "held": c.held}
            if c.face < 0:
                rec["visible"] = round(share(cam, ids, c.corners(), c.uid), 3)
                box = rec["visible"] >= 0.35 and self.box(C.BACK, cam.project(c.corners()), rec["visible"])
                boxes += [box] if box else []
            else:
                rec["corners"], rec["corner_xy"] = [], []
                x0, y0, x1, y1 = self.deck["boxes"][c.face]
                for k, q in enumerate(((x0, y0, x1, y1), (D.CARD_W - x1, D.CARD_H - y1, D.CARD_W - x0, D.CARD_H - y0))):
                    quad = c.corners(*q)
                    vis = share(cam, ids, quad, c.uid)
                    box = vis >= C.VIS_MIN and self.box(c.face, cam.project(quad), vis)
                    if box:
                        boxes.append(box)
                        rec["corners"].append(k)
                        rec["corner_xy"].append([round(float(v), 1) for v in quad[:, :2].mean(0)])
            out["cards"].append(rec)
        for s, held in stacks:
            top = s.ring(s.top)
            vis = share(cam, ids, top[::2], s.uid)
            hull = cv2.convexHull(self.side_cam.project(s.solid()).astype(np.float32))[:, 0]
            out["stacks"].append({
                "kind": s.home[0], "spot": s.home[1], "x": round(s.x, 1), "y": round(s.y, 1), "z": round(s.z, 1),
                "chips": list(s.chips), "held": s.held, "visible": round(vis, 3),
                "visible_side": round(share(None, side_ids, hull, s.uid), 3)})
            box = vis >= 0.35 and self.box(C.CHIP0 + R.COLORS.index(s.chips[-1]), cam.project(
                np.concatenate([top[::2], s.ring(s.z)[::2]])), vis)
            boxes += [box] if box else []
        for h in hands:
            x, y, r = h.move.disc(t)
            if abs(x) < 450 + r and abs(y) < 253 + r:
                out["hands"].append({"kind": "hand", "who": h.move.who, "x": round(x, 1), "y": round(y, 1), "r": round(r, 1)})
            out["hands"] += [{"kind": "arm", "who": h.move.who, **dict(zip("xyr", (round(float(v), 1) for v in d)))}
                             for d in h.move.arm_discs(t, self.over_cam)]
        out["boxes"] = boxes
        self.watch(t, out, ids)
        return out

    def felt_seen(self, ids, x, y, r):
        ring = np.column_stack([RING[::4] / R.CHIP_R * r + (x, y), np.zeros(16)])
        return share(self.over_cam, ids, ring, 0) >= 0.75

    def watch(self, t, out, ids):
        """Marks frames that show the state before the cheat ("old") or after it ("new")."""
        if not self.round.watch:
            return
        move, points, _ = self.round.watch
        if isinstance(points, str):
            old = next(th.look for th in self.round.things if th.gone is move and th.kind == "card")
            for key, face in (("old", old), ("new", points)):
                seen = any(c["face"] == face and c.get("corners") and not c["held"] for c in out["cards"])
                if seen and (key == "new" or t < move.act):     # it may peek out while the hand slides it in
                    out["cheat_view"] = key
        elif len(points) == 1:
            kind, n = next(k for k in (("bet", s.number) for s in self.round.layout.spots)
                           if self.round.layout.spot(k[1]).bet.contains(*points[0], 9)) if any(
                s.bet.contains(*points[0], 9) for s in self.round.layout.spots) else next(
                ("payout", s.number) for s in self.round.layout.spots if s.payout.contains(*points[0], 9))
            here = [s for s in out["stacks"] if (s["kind"], s["spot"]) == (kind, n) and not s["held"]]
            clear = all(s["visible"] >= SEEN and s["visible_side"] >= SEEN_SIDE for s in here) if here \
                else self.felt_seen(ids, *points[0], R.CHIP_R)
            if clear and (t <= move.arrive or t >= move.leave or here and t >= move.act):
                out["cheat_view"] = "old" if t < move.act else "new"
        else:                                       # cards taken away with something still owed
            if t > move.leave and all(self.felt_seen(ids, x, y, 6) for x, y in points):
                out["cheat_view"] = "new"
            elif t < move.arrive and any(c["slot"] == self.round.plan.truth["spot"] and c.get("corners")
                                         and not c["held"] for c in out["cards"]):
                out["cheat_view"] = "old"

    def summary(self, frames):
        """The clip's truth.json."""
        cheat = None
        if self.cheat:
            move = self.round.watch[0]
            new = next(f for f in frames if f.get("cheat_view") == "new")
            old = [f for f in frames if f.get("cheat_view") == "old" and f["t"] < new["t"]]
            cheat = {**self.round.plan.truth, "expected_alert": sim.CHEATS[self.cheat], "t_event": new["t"],
                     "frame": new["i"], "t_before": old[-1]["t"], "frame_before": old[-1]["i"],
                     "t_hand_acts": round(move.act, 3), "by": move.who}
        return {"data": LABEL, "never_train_on_this": True, "seed": self.seed, "cheat": cheat,
                "deck": self.deck_name, "chip_style": "held out", "fps": FPS, "n_frames": len(frames),
                "seconds": round(len(frames) / FPS, 2), "honest_but_odd": self.round.plan.odd_things,
                "classes": C.CLASSES, "box_format": "class, left, top, width, height (overhead px), visible share",
                "event_format": "t_event is the first frame where the changed state can be seen on the table; "
                                "t_hand_acts is when the hand does it",
                "hand_format": "kind hand: the palm and fingers, true place on the table. kind arm: discs along the "
                               "wrist and sleeve, where they appear on the table plane from overhead",
                "corner_format": "0 is the index at the card's top left, 1 at its bottom right",
                "layout": self.round.layout.to_dict(),
                "cameras": {"overhead": camera_dict(self.over_cam), "side": camera_dict(self.side_cam)},
                "frames": frames}


# ---- the ledger on perfect reads

def observation(frame):
    """What a perfect detector and stack reader would tell the ledger about this frame."""
    obs = {"t": frame["t"], "cards": [], "backs": [], "stacks": [],
           "hands": [{"kind": h.get("kind", "hand"), "x": h["x"], "y": h["y"], "r": h["r"]} for h in frame["hands"]]}
    for c in frame["cards"]:
        center = {"card_x": c["x"], "card_y": c["y"], "conf": 1.0}
        if c["face"] == "back":
            if c["visible"] >= 0.35:
                obs["backs"].append({"x": c["x"], "y": c["y"], **center})
        else:
            obs["cards"] += [{"face": c["face"], "x": x, "y": y, **center} for x, y in c["corner_xy"]]
    for s in frame["stacks"]:
        if s["visible"] >= SEEN:
            obs["stacks"].append({"x": s["x"], "y": s["y"], "conf": 1.0,
                                  "chips": list(s["chips"]) if s["visible_side"] >= SEEN_SIDE else None})
    return obs


def judge(truth):
    """(passed, verdict, t_event error, alerts) of the ledger on a clip's truth."""
    ledger, events = Ledger(Layout.from_dict(truth["layout"])), []
    for f in truth["frames"]:
        events += ledger.step(observation(f))
    alerts = [e for e in events if e["type"] in ALERTS]
    verdict, error, spare = sim.judge({"alerts": alerts, "truth": truth["cheat"]})
    return verdict in ("honest", "caught") and not spare, verdict, error, alerts


# ---- files

def held_out_decks(folder):
    found = sorted(q for q in Path(folder).glob("*.npz") if q.stem.split("_")[0] in HELD_OUT)
    if not found:
        raise SystemExit(f"no held-out deck (knoll_*.npz, spatz_*.npz, test_*.npz) in {folder}")
    return found


def load_deck(path):
    z = np.load(path)
    if bool(z["four"]):
        raise SystemExit(f"{path}: truth lists two indices per card, this deck prints four")
    return {k: z[k] for k in ("faces", "boxes", "back", "alpha")}


def ffmpeg_path():
    arm = Path("/opt/homebrew/bin/ffmpeg")          # on a Mac with two Homebrews the other one is emulated
    return str(arm) if arm.exists() else shutil.which("ffmpeg") or sys.exit("ffmpeg not found")


VF = ("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
      "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")


def encoder(path, size, crf, intra, note):
    """A pipe that takes raw BGR frames and writes H.264, bt709."""
    cmd = [ffmpeg_path(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(FPS), "-i", "-", "-vf", VF,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-threads", "1", "-colorspace", "bt709",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart",
           "-metadata", f"title={LABEL}", "-metadata", f"comment={note}"]
    cmd += ["-g", "1", "-bf", "0"] if intra else ["-g", str(FPS)]
    return subprocess.Popen(cmd + [str(path)], stdin=subprocess.PIPE)


def cpu_seconds():
    return sum(getattr(resource.getrusage(w), k) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
               for k in ("ru_utime", "ru_stime"))


def make_clip(job):
    """Write one clip folder. Returns a line for the report."""
    cv2.setNumThreads(1)
    began, cpu = time.time(), cpu_seconds()
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    deck = Path(job["deck"])
    film = Film(job["seed"], job["cheat"], load_deck(deck), not job["truth_only"], deck.stem)
    note = f"{LABEL} test material, never for training; seed {job['seed']}, cheat {job['cheat']}"
    pipes = [] if job["truth_only"] else [
        encoder(out / f"{name}.mp4", cam.size, job["crf"], job["intra"], note)
        for name, cam in (("overhead", film.over_cam), ("side", film.side_cam))]
    frames = []
    for i in range(film.frames):
        if pipes:
            *pictures, truth = film.exposed(i)
            for pipe, picture in zip(pipes, pictures):
                pipe.stdin.write(picture.data if picture.flags.c_contiguous else picture.tobytes())
        else:
            truth = film.shot(i)[2]
        frames.append(truth)
    for pipe in pipes:
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError(f"ffmpeg failed for {out}")
    truth = {"command": job["command"], **film.summary(frames)}
    (out / "truth.json").write_text(json.dumps(truth, separators=(",", ":")))
    passed, verdict, error, alerts = judge(truth)
    return {"clip": out.name, "seed": job["seed"], "cheat": job["cheat"], "seconds": truth["seconds"],
            "cpu_seconds": round(cpu_seconds() - cpu, 1), "wall_seconds": round(time.time() - began, 1),
            "ledger_ok": passed, "ledger": verdict, "t_event_error_s": error if error is None else round(error, 3),
            "alerts": [(a["type"], a["spot"], round(a["t_event"], 2)) for a in alerts]}


def sheet(folder, out, width=760):
    """Stills of a clip from its videos: before, during and after the cheat, or spread over an honest one."""
    folder = Path(folder)
    truth = json.loads((folder / "truth.json").read_text())
    n, cheat = truth["n_frames"], truth["cheat"]
    if cheat:
        act = round(cheat["t_hand_acts"] * FPS)
        picks = [("before", cheat["frame_before"]), ("hand coming", (cheat["frame_before"] + act) // 2), ("hand acts", act),
                 ("hand leaving", max(act + 1, cheat["frame"] - 2)), ("event", cheat["frame"]),
                 ("after", min(cheat["frame"] + 20, n - 1))]
    else:
        picks = [("", int(n * k)) for k in (0.08, 0.25, 0.42, 0.6, 0.78, 0.92)]
    rows = []
    for name, size in (("overhead", (1920, 1080)), ("side", (1280, 720))):
        video = cv2.VideoCapture(str(folder / f"{name}.mp4"))
        got, want = {}, {i for _, i in picks}
        for i in range(max(want) + 1):
            ok, img = video.read()
            if ok and i in want:
                got[i] = img
        row = []
        for text, i in picks:
            img = cv2.resize(got[i], (width, width * size[1] // size[0]), interpolation=cv2.INTER_AREA)
            img[:34] //= 3
            cv2.putText(img, f"rendered  {text}  frame {i}  {i / FPS:.2f} s", (10, 24), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            row.append(img)
        rows += [np.hstack(row[:3]), np.hstack(row[3:])]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("clip", "set"):
        p = sub.add_parser(name)
        p.add_argument("--decks", required=True, help="folder with test decks: knoll_*.npz, spatz_*.npz, test_*.npz")
        p.add_argument("--deck", choices=["knoll", "spatz"], help="default: the seed chooses")
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--crf", type=int, default=16)
        p.add_argument("--intra", action="store_true", help="every frame a key frame")
        p.add_argument("--truth-only", action="store_true", help="truth.json without pictures, many times faster")
    sub.choices["clip"].add_argument("--cheat", choices=["none", *sim.CHEATS], default="none")
    sub.choices["set"].add_argument("--n", type=int, default=6, help="this many honest and this many cheat clips")
    sub.choices["set"].add_argument("--jobs", type=int, default=2, help="clips at a time; each also runs two encoders")
    p = sub.add_parser("check")
    p.add_argument("folders", nargs="+")
    p = sub.add_parser("sheet")
    p.add_argument("folder")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "sheet":
        return sheet(a.folder, a.out)
    if a.what == "check":
        failed = 0
        for path in sorted(q for f in a.folders for q in Path(f).rglob("truth.json")):
            passed, verdict, error, alerts = judge(json.loads(path.read_text()))
            failed += not passed
            print("ok  " if passed else "FAIL", path.parent.name, verdict, "" if error is None else f"{error:+.3f} s",
                  [(e["type"], e["spot"], round(e["t_event"], 2)) for e in alerts])
        return failed > 0
    decks = held_out_decks(a.decks)
    if a.deck:
        decks = [d for d in decks if d.stem.startswith(a.deck)]
    common = {"crf": a.crf, "intra": a.intra, "truth_only": a.truth_only, "command": "python " + " ".join(sys.argv)}

    def job(seed, cheat, out):
        return {**common, "seed": seed, "cheat": cheat, "out": str(out),
                "deck": str(decks[random.Random(f"deck/{seed}").randrange(len(decks))])}
    if a.what == "clip":
        r = make_clip(job(a.seed, None if a.cheat == "none" else a.cheat, a.out))
        print(json.dumps(r))
        return not r["ledger_ok"]
    cheats = [None] * a.n + [list(sim.CHEATS)[i % len(sim.CHEATS)] for i in range(a.n)]
    jobs = [job(a.seed + i, c, Path(a.out) / f"{c or 'honest'}_{a.seed + i:04d}") for i, c in enumerate(cheats)]
    began = time.time()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = []
        for r in pool.map(make_clip, jobs):
            rows.append(r)
            print(json.dumps(r), flush=True)
    report = {"data": LABEL, "command": common["command"], "clips": rows, "wall_seconds": round(time.time() - began, 1),
              "cpu_seconds_per_clip": round(sum(r["cpu_seconds"] for r in rows) / len(rows), 1),
              "ledger": dict(Counter(("ok " if r["ledger_ok"] else "FAILED ") + (r["cheat"] or "honest") for r in rows))}
    (Path(a.out) / "set.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{len(rows)} clips, {report['cpu_seconds_per_clip']} CPU s each, {report['ledger']}")
    return not all(r["ledger_ok"] for r in rows)


if __name__ == "__main__":
    sys.exit(main())
