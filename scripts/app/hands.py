"""Hands over the table, from the fixed overhead camera: discs in table mm, as the ledger wants them.

    finder = HandFinder(overhead_view)
    discs = finder(picture, seconds)            # {"kind": "hand" or "arm", "x", "y", "r"}

A hand always comes in over the edge of the picture. So whatever is new against the resting table and
hangs together with the edge is an arm, and its far end is the hand, sleeve, glove or blur alike. Cards
and chips that were put down don't touch the edge, so they become part of the resting table. The table's
look before that is remembered too: what comes back is not new.
The table must be free of hands in the first frame.
"""
import cv2
import numpy as np

WIDTH = 480                 # the picture is shrunk to this first
REACH_MM = 125.0            # this much of the far end is hand, the rest is arm
HAND_R = (45.0, 75.0)       # a hand disc stays between these, mm
ARM_R = 14.0                # thinner leftovers are no arm, mm
KEEP_S = 1.0                # a look of the table that lasted this long is remembered when it changes
REST_S = 0.3                # what holds still this long, away from hands, is part of the table
THIN_MM = 13.0              # and it is somewhere at least this far from its own outline
SMALLEST_MM2 = 900.0        # a hand's part in the picture is larger than this


def total(img):
    return cv2.transform(img, np.ones((1, 3), np.float32))


def largest(img):
    b, g, r = cv2.split(img)
    return cv2.max(cv2.max(b, g), r)


class HandFinder:
    def __init__(self, view, color=16.0, dark=0.45, bright=1.35):
        w, h = view.size
        self.size = (WIDTH, round(h * WIDTH / w))
        self.view, self.k = view, w / WIDTH
        self.color, self.dark, self.bright = color, dark, bright
        a, b = view.mm(w / 2, h / 2), view.mm(w / 2 + 100, h / 2)
        self.mm = np.hypot(b[0] - a[0], b[1] - a[1]) / 100 * self.k         # one small pixel, in mm
        self.rest = self.before = self.held = self.since = self.age = self.shade = None
        self.t = 0.0
        self.mask = np.zeros(self.size[::-1], np.uint8)

    def __call__(self, picture, t):
        img = cv2.GaussianBlur(cv2.resize(picture, self.size, interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32)
        if self.rest is None or t < self.t:
            self.rest, self.before, self.held = img.copy(), img.copy(), img.copy()
            self.since, self.age = np.zeros((2, *img.shape[:2]), np.float32)
        new, self.shade = self.changed(img, self.rest)
        if new.any():
            new &= self.changed(img, self.before)[0]
        new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        self.mask = self.from_edge(new)
        self.settle(img, t - self.t if self.t else 0.0)
        self.t = t
        return self.discs(self.mask)

    def look(self, frame):
        """The same for one of the app's frames."""
        return self(frame.overhead, frame.t)

    def changed(self, img, rest):
        """(new things, shadows): a shadow keeps the color of what it falls on and only dims it."""
        rest = cv2.add(rest, (1.0, 1.0, 1.0, 0))
        k = cv2.divide(total(cv2.multiply(img, rest)), total(cv2.multiply(rest, rest)))
        off = cv2.sqrt(total(cv2.pow(cv2.subtract(img, cv2.multiply(rest, cv2.merge([k, k, k]))), 2)))
        jump = largest(cv2.absdiff(img, rest))
        new = ((off > self.color) | (k < self.dark) | (k > self.bright)) & (jump > 12)
        return new.astype(np.uint8), (k < 0.92) & ~new & (jump > 4)

    def from_edge(self, new):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(new)
        h, w = new.shape
        out = np.zeros_like(new)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area * self.mm ** 2 < SMALLEST_MM2 or not (x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2):
                continue
            part = np.pad((labels[y:y + bh, x:x + bw] == i).astype(np.uint8), 1)
            if cv2.distanceTransform(part, cv2.DIST_L2, 5).max() * self.mm >= THIN_MM:
                out[y:y + bh, x:x + bw] |= part[1:-1, 1:-1]
        return out

    def settle(self, img, dt):
        """Whatever has not moved for a while is the table now, but never a hand, nor a shadow while one is there."""
        near = cv2.dilate(self.mask, np.ones((9, 9), np.uint8)) > 0
        moved = (largest(cv2.absdiff(img, self.held)) > 9) | near
        cv2.copyTo(img, moved.astype(np.uint8), self.held)
        self.since = np.where(moved, 0, self.since + dt).astype(np.float32)
        ready = self.since >= REST_S
        if self.mask.any():
            ready &= ~self.shade
        self.age += dt
        other = ready & (largest(cv2.absdiff(img, self.rest)) > 12)
        if other.any():
            cv2.copyTo(self.rest, (other & (self.age >= KEEP_S)).astype(np.uint8), self.before)
            cv2.copyTo(img, other.astype(np.uint8), self.rest)
            self.age[other] = 0
        cv2.accumulateWeighted(img, self.rest, 0.3, ready.astype(np.uint8))

    def discs(self, mask):
        found = []
        n, labels = cv2.connectedComponents(mask)
        for i in range(1, n):
            part = (labels == i).astype(np.uint8)
            ys, xs = np.nonzero(part)
            h, w = part.shape
            rim = (xs <= 2) | (ys <= 2) | (xs >= w - 3) | (ys >= h - 3)
            entry = np.array([xs[rim].mean(), ys[rim].mean()])
            away = np.hypot(xs - entry[0], ys - entry[1])
            tip = np.array([xs, ys], float)[:, away >= np.quantile(away, 0.995)].mean(1)
            from_tip = np.hypot(xs - tip[0], ys - tip[1])
            hand = from_tip * self.mm < REACH_MM
            c = np.array([np.median(xs[hand]), np.median(ys[hand])])
            r = np.quantile(np.hypot(xs[hand] - c[0], ys[hand] - c[1]), 0.9) * self.mm
            found.append(self.disc("hand", c, float(np.clip(r, *HAND_R))))
            rest = part.copy()
            rest[ys[hand], xs[hand]] = 0
            found += self.arm(np.pad(rest, 1, mode="edge"))
        return found

    def arm(self, rest):
        """The fewest large discs that cover it: the thickest place first, then what it leaves over."""
        out, depth = [], cv2.distanceTransform(rest, cv2.DIST_L2, 5)
        for _ in range(16):
            _, r, _, (x, y) = cv2.minMaxLoc(depth)
            if r * self.mm < ARM_R:
                break
            out.append(self.disc("arm", (x - 1, y - 1), r * self.mm * 1.15))
            cv2.circle(depth, (x, y), int(r), 0, -1)
        return out

    def disc(self, kind, at, r):
        x, y = self.view.mm((at[0] + 0.5) * self.k, (at[1] + 0.5) * self.k)
        return {"kind": kind, "x": round(float(x), 1), "y": round(float(y), 1), "r": round(r, 1)}
