"""A small table renderer: flat cards, round chips and a felt, seen by a real pinhole camera.

Units are millimeters. The table is the plane z = 0, seen from above: x right, y up the image
(away from the players), z toward the camera. A card's own mm run right and down from its top left.
Everything is drawn back to front with OpenCV, and every pixel's owner goes into an id map, so a
label says how much of an object is really visible.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

try:
    from . import decks as D
except ImportError:
    import decks as D

CHIP_R, CHIP_H = 19.6, 3.3                 # a 39 mm chip, 3.3 mm thick
COLORS = ["red", "green", "black"]
# base ink per color, BGR
CHIP_BGR = {"red": (45, 40, 185), "green": (75, 120, 30), "black": (38, 36, 36)}
SHIFT = 4
ONE = 1 << SHIFT


class Camera:
    """Pinhole camera at `eye` looking at `target`; `f` in pixels; image size (w, h)."""

    def __init__(self, eye, target, f, size, up=(0, 1, 0), roll=0.0):
        eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
        z = target - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, up)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        c, s = np.cos(roll), np.sin(roll)
        self.R = np.stack([c * x + s * y, -s * x + c * y, z])
        self.eye, self.f, self.size = eye, f, size
        self.c = np.array([size[0] / 2, size[1] / 2], float)

    def project(self, p):
        q = (np.asarray(p, float) - self.eye) @ self.R.T
        return q[..., :2] / q[..., 2:3] * self.f + self.c

    def scaled(self, s):
        o = object.__new__(Camera)
        o.R, o.eye, o.f = self.R, self.eye, self.f * s
        o.size = (int(round(self.size[0] * s)), int(round(self.size[1] * s)))
        o.c = self.c * s
        return o


    def window(self, x0, y0, w, h):
        """The same camera, but only this rectangle of its image."""
        o = object.__new__(Camera)
        o.R, o.eye, o.f, o.size = self.R, self.eye, self.f, (int(w), int(h))
        o.c = self.c - (x0, y0)
        return o


def overhead(width_mm=900.0, height_mm=650.0, size=(1920, 1080), center=(0, 0), tilt=(0, 0), roll=0.0):
    """A camera straight above the table that sees width_mm across."""
    f = size[0] * height_mm / width_mm
    eye = (center[0] + tilt[0], center[1] + tilt[1], height_mm)
    return Camera(eye, (center[0], center[1], 0), f, size, roll=roll)


@dataclass
class Card:
    x: float
    y: float
    rot: float                             # radians
    face: int                              # class id 0-51, or -1 for the back
    z: float = 0.0
    uid: int = 0

    def corners(self, x0=0.0, y0=0.0, x1=D.CARD_W, y1=D.CARD_H):
        """World corners of a rectangle given in card mm (origin at the card's top left)."""
        p = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float) - (D.CARD_W / 2, D.CARD_H / 2)
        p[:, 1] *= -1                                  # card mm run down, table y runs up
        c, s = np.cos(self.rot), np.sin(self.rot)
        q = np.stack([p[:, 0] * c - p[:, 1] * s + self.x, p[:, 0] * s + p[:, 1] * c + self.y], 1)
        return np.column_stack([q, np.full(4, self.z)])


@dataclass
class Stack:
    x: float
    y: float
    chips: list                            # color names, bottom to top
    uid: int = 0
    jitter: list = field(default_factory=list)     # (dx, dy, rotation) per chip


@dataclass
class Hand:
    x: float                               # palm center
    y: float
    rot: float                             # direction the fingers point
    size: float = 1.0
    skin: tuple = (120, 150, 200)
    sleeve: tuple = (60, 60, 60)
    pose: tuple = ()                       # finger lengths and spreads
    z: float = 30.0
    uid: int = 0


def _poly(img, pts, color, aa=True):
    cv2.fillPoly(img, [np.round(np.asarray(pts) * ONE).astype(np.int32)], color,
                 cv2.LINE_AA if aa else cv2.LINE_8, SHIFT)


class ChipStyle:
    """How one maker's chips look: edge stripes, top face, wear. Drawn, no casino's design."""

    def __init__(self, rng, held_out=False):
        self.stripes = int(rng.choice([5, 7] if held_out else [4, 6, 8]))
        self.duty = rng.uniform(0.18, 0.42)
        self.stripe = np.array([rng.uniform(200, 245)] * 3) + rng.uniform(-12, 6, 3)
        self.double = rng.random() < (0.5 if held_out else 0.25)
        self.plain = rng.random() < 0.12
        self.rim = rng.uniform(0.35, 0.95)             # darkness of the groove between chips
        self.inlay = rng.uniform(0.45, 0.70)
        self.inlay_kind = int(rng.integers(3))
        self.base = {c: np.clip(np.array(v, float) * rng.uniform(0.75, 1.3) + rng.uniform(-14, 14, 3), 12, 235)
                     for c, v in CHIP_BGR.items()}
        self.spec = rng.uniform(0.0, 0.35)
        self.tops = {c: self._top(c, rng) for c in COLORS}

    def is_stripe(self, a):
        """a: angle on the chip in radians."""
        if self.plain:
            return np.zeros_like(a, bool)
        u = (a / (2 * np.pi) * self.stripes) % 1.0
        on = u < self.duty
        if self.double:
            on &= np.abs(u - self.duty / 2) > self.duty * 0.14
        return on

    def _top(self, color, rng, n=160):
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        u, v = (xx + 0.5) / n * 2 - 1, (yy + 0.5) / n * 2 - 1
        r, a = np.hypot(u, v), np.arctan2(v, u) % (2 * np.pi)
        img = np.empty((n, n, 3), np.float32)
        img[:] = self.base[color]
        ring = (r > self.inlay + 0.08) & self.is_stripe(a)
        img[ring] = self.stripe
        if self.inlay_kind:
            img[r < self.inlay] = self.stripe * 0.97 if self.inlay_kind == 1 else self.base[color] * 1.25 + 12
            img[np.abs(r - self.inlay) < 0.025] = self.base[color] * 0.6
            if rng.random() < 0.6:                      # a made-up mark: a small star or disc
                k = int(rng.integers(3, 7))
                img[(r < 0.28 * (1 + 0.35 * np.cos(k * a)))] = self.base[color] * 0.8
        img[r > 0.95] *= 0.8
        return np.clip(img, 0, 255)


class Scene:
    def __init__(self, cam, rng, deck, style, ss=1.5):
        self.cam0, self.cam, self.rng, self.deck, self.style = cam, cam.scaled(ss), rng, deck, style
        w, h = self.cam.size
        self.img = np.zeros((h, w, 3), np.float32)
        self.ids = np.zeros((h, w), np.uint16)
        a = rng.uniform(0, 2 * np.pi)
        el = rng.uniform(0.5, 1.45)
        self.light = np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
        self.ambient = rng.uniform(0.45, 0.8)
        self.shadow_k = rng.uniform(0.15, 0.55)
        self.warm = np.array([rng.uniform(0.82, 1.06), rng.uniform(0.95, 1.02), rng.uniform(0.95, 1.1)])

    # table -----------------------------------------------------------------------------------
    def felt(self, color, spots=(), lines=(230, 230, 230), pattern=True):
        w, h = self.cam.size
        rng = self.rng
        g = np.empty((h, w, 3), np.float32)
        g[:] = np.asarray(color, np.float32)
        fine = rng.normal(0, 1, (h // 2 + 1, w // 2 + 1)).astype(np.float32)
        fine = cv2.resize(cv2.GaussianBlur(fine, (0, 0), 0.8), (w, h))
        coarse = cv2.resize(rng.normal(0, 1, (7, 12)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        k = rng.uniform(2, 10)
        g *= (1 + (fine * k + coarse * rng.uniform(2, 7)) / 100)[..., None]
        for (x, y, r) in spots:
            t = np.linspace(0, 2 * np.pi, 60)
            ring = self.cam.project(np.stack([x + r * np.cos(t), y + r * np.sin(t), t * 0], 1))
            th = max(1, int(round(rng.uniform(1.0, 2.5) * self.cam.f / self.cam.eye[2])))
            cv2.polylines(g, [np.round(ring * ONE).astype(np.int32)], True, lines, th, cv2.LINE_AA, SHIFT)
        self.img = g

    def _shadow(self, polys, height):
        """Darken the table under an object of the given height (mm)."""
        off = self.light[:2] / max(self.light[2], 0.3) * -height
        pts = [self.cam.project(np.column_stack([p[:, :2] + off, np.zeros(len(p))])) for p in polys]
        allp = np.concatenate(pts)
        blur = max(0.8, height * 0.35 * self.cam.f / self.cam.eye[2] + 1.2)
        pad = int(blur * 3) + 2
        w, h = self.cam.size
        x0, y0 = np.floor(allp.min(0)).astype(int) - pad
        x1, y1 = np.ceil(allp.max(0)).astype(int) + pad
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            return
        q = 1 if blur < 4 else 4                       # soft shadows are drawn small
        m = np.zeros(((y1 - y0) // q + 1, (x1 - x0) // q + 1), np.float32)
        for p in pts:
            _poly(m, (p - (x0, y0)) / q, 1.0)
        m = cv2.GaussianBlur(m, (0, 0), blur / q)
        if q > 1:
            m = cv2.resize(m, (x1 - x0, y1 - y0))
        self.img[y0:y1, x0:x1] *= 1 - self.shadow_k * m[:y1 - y0, :x1 - x0, None]

    # objects ---------------------------------------------------------------------------------
    def card(self, c):
        quad = self.cam.project(c.corners())
        self._shadow([c.corners()], 0.8 + c.z)
        tex = self.deck["back"] if c.face < 0 else self.deck["faces"][c.face]
        w, h = self.cam.size
        x0, y0 = np.maximum(np.floor(quad.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(quad.max(0)).astype(int) + 1, (w, h))
        if x1 <= x0 or y1 <= y0:
            return
        src = np.array([(0, 0), (D.W, 0), (D.W, D.H), (0, D.H)], np.float32)
        M = cv2.getPerspectiveTransform(src, (quad - (x0, y0)).astype(np.float32))
        side = np.linalg.norm(quad[1] - quad[0]) / D.W
        if side < 0.8:                                 # shrink first, so thin strokes don't alias
            tex = cv2.GaussianBlur(tex, (0, 0), 0.45 / side)
        t = cv2.warpPerspective(tex, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        a = cv2.warpPerspective(self.deck["alpha"], M, (x1 - x0, y1 - y0)).astype(np.float32) / 255
        t *= self.rng.uniform(0.93, 1.0)
        if self.rng.random() < 0.35:                   # a soft sheen across the card
            gx = np.linspace(-1, 1, x1 - x0, dtype=np.float32)
            gy = np.linspace(-1, 1, y1 - y0, dtype=np.float32)[:, None]
            d = self.rng.uniform(-1, 1, 3)
            t += np.clip(1 - np.abs(gx * d[0] + gy * d[1] + d[2]) * 2, 0, 1)[..., None] * self.rng.uniform(5, 45)
        roi = self.img[y0:y1, x0:x1]
        roi += (np.minimum(t, 255) - roi) * a[..., None]
        self.ids[y0:y1, x0:x1][a > 0.5] = c.uid

    def stack(self, s):
        cam, st, rng = self.cam, self.style, self.rng
        t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        ring = np.stack([np.cos(t), np.sin(t)], 1)
        if not s.jitter:
            s.jitter = [(*rng.normal(0, 0.45, 2), rng.uniform(0, 2 * np.pi)) for _ in s.chips]
        base = np.array([s.x, s.y])
        height = len(s.chips) * CHIP_H
        self._shadow([np.column_stack([ring * CHIP_R + base, 0 * t])], 1.0)
        self._shadow([np.column_stack([ring * CHIP_R + base, 0 * t])], height)
        for i, col in enumerate(s.chips):
            dx, dy, a0 = s.jitter[i]
            c = base + (dx, dy)
            z0, z1 = i * CHIP_H, (i + 1) * CHIP_H
            lo = cam.project(np.column_stack([ring * CHIP_R + c, np.full(64, z0)]))
            hi = cam.project(np.column_stack([ring * CHIP_R + c, np.full(64, z1)]))
            mid = np.roll(t, -1) * 0.5 + t * 0.5
            mid[-1] = t[-1] + np.pi / 64
            nrm = np.stack([np.cos(mid), np.sin(mid)], 1)
            center = np.column_stack([nrm * CHIP_R + c, np.full(64, (z0 + z1) / 2)])
            front = np.einsum("ij,ij->i", (cam.eye - center)[:, :2], nrm) > 0
            shade = self.ambient + (1 - self.ambient) * np.clip(nrm @ self.light[:2], 0, 1)
            shade += st.spec * np.clip(nrm @ self.light[:2], 0, 1) ** 12
            stripe = st.is_stripe((mid - a0) % (2 * np.pi))
            order = np.nonzero(front)[0]
            sil = np.concatenate([lo, hi])
            hull = cv2.convexHull(sil.astype(np.float32))[:, 0]
            _poly(self.img, hull, (st.base[col] * 0.55).tolist())
            _poly(self.ids, hull, int(s.uid), aa=False)
            for j in order:
                k = (j + 1) % 64
                cc = (st.stripe if stripe[j] else st.base[col]) * shade[j]
                _poly(self.img, [lo[j], lo[k], hi[k], hi[j]], cc.tolist(), aa=False)
            # the groove: a dark line at the foot of the chip and a light one at its upper rim
            px = np.linalg.norm(hi[order[len(order) // 2]] - lo[order[len(order) // 2]]) if len(order) else 0
            if px > 1.5:
                run = order[np.argsort((mid[order] - mid[order].mean()) % (2 * np.pi))]
                gap = np.nonzero(np.diff(run) > 1)[0]
                if len(gap):
                    run = np.concatenate([run[gap[0] + 1:], run[:gap[0] + 1]])
                th = max(1, int(round(px * 0.16)))
                line = np.round(lo[run] * ONE).astype(np.int32)
                over = self._line_alpha(line, th)
                self._blend(over, np.array([12, 12, 12.0]), st.rim)
                line = np.round((hi[run] * 0.88 + lo[run] * 0.12) * ONE).astype(np.int32)
                self._blend(self._line_alpha(line, th), np.array([235, 235, 235.0]), 0.18 * (1 - st.rim) + 0.05)
            self._disc(st.tops[col], c, z1, a0, self.ambient + (1 - self.ambient) * self.light[2])

    def _line_alpha(self, line, th):
        p = line[:, :] / ONE
        w, h = self.cam.size
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - th - 1, 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + th + 1, (w, h))
        if x1 <= x0 or y1 <= y0:
            return None
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.polylines(m, [line - np.array([x0, y0]) * ONE], False, 255, th, cv2.LINE_AA, SHIFT)
        return (x0, y0, x1, y1, m.astype(np.float32) / 255)

    def _blend(self, over, color, k):
        if over is None:
            return
        x0, y0, x1, y1, m = over
        roi = self.img[y0:y1, x0:x1]
        roi += (color - roi) * (m * k)[..., None]

    def _disc(self, tex, c, z, rot, shade):
        n = tex.shape[0]
        cs, sn = np.cos(rot), np.sin(rot)
        sq = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float) * CHIP_R
        sq = np.stack([sq[:, 0] * cs - sq[:, 1] * sn + c[0], sq[:, 0] * sn + sq[:, 1] * cs + c[1]], 1)
        quad = self.cam.project(np.column_stack([sq, np.full(4, z)]))
        w, h = self.cam.size
        x0, y0 = np.maximum(np.floor(quad.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(quad.max(0)).astype(int) + 1, (w, h))
        if x1 <= x0 or y1 <= y0:
            return
        M = cv2.getPerspectiveTransform(np.array([(0, 0), (n, 0), (n, n), (0, n)], np.float32),
                                        (quad - (x0, y0)).astype(np.float32))
        t = cv2.warpPerspective(tex, M, (x1 - x0, y1 - y0), borderMode=cv2.BORDER_REPLICATE) * shade
        a = np.zeros((n, n), np.float32)
        cv2.circle(a, (n // 2, n // 2), n // 2 - 1, 1.0, -1, cv2.LINE_AA)
        a = cv2.warpPerspective(a, M, (x1 - x0, y1 - y0))
        roi = self.img[y0:y1, x0:x1]
        roi += (np.minimum(t, 255) - roi) * a[..., None]

    def hand(self, hd):
        """A plain hand: palm, five round-ended fingers, wrist and sleeve. It hides things and
        casts a shadow; it is not meant to teach a detector what real hands look like."""
        c, s = np.cos(hd.rot), np.sin(hd.rot)
        R = np.array([[c, -s], [s, c]])
        k = hd.size
        parts = [(np.array([0, 0.0]), np.array([-60 * k, 0]), 40 * k, 30 * k, hd.skin),
                 (np.array([-60 * k, 0]), np.array([-420 * k, 0]), 34 * k, 48 * k, hd.sleeve)]
        for i, (length, spread) in enumerate(hd.pose):
            root = np.array([25 * k, (i - 1.5) * 19 * k]) if i < 4 else np.array([-25 * k, 34 * k])
            tip = root + np.array([np.cos(spread), np.sin(spread)]) * length * k
            parts.append((root, tip, 10.5 * k, 8.5 * k, hd.skin))
        t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        ring = np.stack([np.cos(t), np.sin(t)], 1)
        polys = []
        for a, b, ra, rb, col in parts:
            p = np.concatenate([a + ring * ra, b + ring * rb]).astype(np.float32)
            p = cv2.convexHull(p)[:, 0] @ R.T + (hd.x, hd.y)
            polys.append((np.column_stack([p, np.full(len(p), hd.z)]), col))
        self._shadow([p for p, _ in polys], hd.z)
        for p, col in polys[1:2] + polys[:1] + polys[2:]:
            q = self.cam.project(p)
            shade = self.rng.uniform(0.92, 1.05)
            _poly(self.img, q, (np.array(col, float) * shade * 0.78).tolist())
            m = q.mean(0)
            _poly(self.img, (q - m) * 0.86 + m, (np.array(col, float) * shade).tolist())
            _poly(self.ids, q, int(hd.uid), aa=False)

    # camera ----------------------------------------------------------------------------------
    def shoot(self, blur=0.6, noise=4.0, quality=88, motion=None):
        """Light falloff, white balance, lens blur, down to camera pixels, noise and JPEG."""
        rng = self.rng
        w, h = self.cam0.size
        img = self.img * self.warm
        gx = np.linspace(-1, 1, w, dtype=np.float32)
        gy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        d = rng.uniform(-0.18, 0.18, 2)
        img = cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        img *= (1 + gx * d[0] + gy * d[1] - rng.uniform(0, 0.15) * (gx ** 2 + gy ** 2))[..., None]
        if motion is not None:
            n, ang = motion
            ker = np.zeros((n, n), np.float32)
            v = np.array([np.cos(ang), np.sin(ang)]) * (n - 1) / 2
            m = (n - 1) / 2
            cv2.line(ker, tuple(np.round(m - v).astype(int).tolist()), tuple(np.round(m + v).astype(int).tolist()), 1.0)
            img = cv2.filter2D(img, -1, ker / ker.sum())
        if blur > 0.2:
            img = cv2.GaussianBlur(img, (0, 0), blur)
        gain = rng.uniform(0.7, 1.2) if rng.random() < 0.85 else rng.uniform(0.3, 0.7)
        img = 255 * np.clip(img * gain / 255, 0, 1) ** rng.uniform(0.85, 1.15)
        nz = rng.normal(0, 1, (h, w, 1)).astype(np.float32) * noise + rng.normal(0, 1, (h // 2, w // 2, 3)).astype(
            np.float32).repeat(2, 0).repeat(2, 1)[:h, :w] * noise * 0.4 if h % 2 == 0 and w % 2 == 0 else 0
        img = np.clip(img + nz, 0, 255).astype(np.uint8)
        if quality:
            img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1], 1)
        return img

    def visible(self, quad_world, uid):
        """Share of a world quad's pixels that still belong to object uid."""
        q = self.cam.project(quad_world)
        w, h = self.cam.size
        x0, y0 = np.floor(q.min(0)).astype(int)
        x1, y1 = np.ceil(q.max(0)).astype(int) + 1
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        _poly(m, q - (x0, y0), 1, aa=False)
        total = int(m.sum())
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if cx1 <= cx0 or cy1 <= cy0 or total == 0:
            return 0.0
        own = self.ids[cy0:cy1, cx0:cx1] == uid
        return float((own & (m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] > 0)).sum()) / total
