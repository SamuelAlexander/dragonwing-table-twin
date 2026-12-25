"""Filmed rounds: the cameras' geometry, truth that sits on the ink, a visible event, repeatable frames."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("table", "tablegen"):
    sys.path.insert(0, str(ROOT / "scripts" / folder))
import compose as C  # noqa: E402
import decks as D  # noqa: E402
import film as F  # noqa: E402
import render as R  # noqa: E402
import sim  # noqa: E402

PER_CHEAT = {"late_chip_added": 34, "late_chip_removed": 47, "card_swap": 24, "overpay": 52, "underpay": 37,
             "loss_not_collected": 56}      # short rounds


@pytest.fixture(scope="module")
def deck():
    """52 plain cards, each with its number as six windows in a black box, in two corners; it needs no card art."""
    faces = np.full((52, D.H, D.W, 3), 245, np.uint8)
    for i in range(52):
        faces[i, 15:81, 15:46] = 0
        for bit in range(6):
            if i >> bit & 1:
                y, x = 19 + bit // 2 * 20, 19 + bit % 2 * 13
                faces[i, y:y + 16, x:x + 10] = 245
        faces[i] = np.minimum(faces[i], faces[i][::-1, ::-1])
    boxes = np.tile(np.float32([3, 3, 9.2, 16.2]), (52, 1))
    return {"faces": faces, "boxes": boxes, "back": D.draw_back(np.random.default_rng(0)), "alpha": D._rounded(15)}


def _half_turn(i):
    """The number that card i shows upside down."""
    return int(f"{i:06b}"[::-1], 2) if int(f"{i:06b}"[::-1], 2) < 52 else i


def summary(seed, cheat, deck):
    film = F.Film(seed, cheat, deck, pictures=False)
    return json.loads(json.dumps(film.summary([film.shot(i)[2] for i in range(film.frames)])))


@pytest.fixture(scope="module")
def late(deck):
    """A late chip, with pictures: (film, truth)."""
    film = F.Film(PER_CHEAT["late_chip_added"], "late_chip_added", deck)
    return film, summary(film.seed, film.cheat, deck)


# the cameras

def test_homographies(late):
    _, truth = late
    points = np.array([(x, y) for s in truth["layout"]["spots"] for c in (s["bet"], s["payout"])
                       for x, y in ((c["x"] - 40, c["y"]), (c["x"] + 40, c["y"]), (c["x"], c["y"] - 40))], float)
    for cam in truth["cameras"].values():
        H, K, Rot, t = (np.array(cam[k]) for k in ("table_mm_to_px", "K", "R_table_to_camera", "t_mm"))
        q = np.column_stack([points, np.ones(len(points))]) @ H.T
        q = q[:, :2] / q[:, 2:]
        p = (np.column_stack([points, np.zeros(len(points))]) @ Rot.T + t) @ K.T
        assert np.allclose(q, p[:, :2] / p[:, 2:], atol=1e-6)
        assert (q > 0).all() and (q < cam["size"]).all()        # all six circles are in both pictures
    H = np.array(truth["cameras"]["overhead"]["table_mm_to_px"])
    a, b = (H @ (x, 0, 1) for x in (-100, 100))
    assert np.linalg.norm(a[:2] / a[2] - b[:2] / b[2]) / 200 == pytest.approx(2.13, abs=0.02)
    eye = np.array(truth["cameras"]["side"]["eye_mm"])
    assert np.degrees(np.arctan2(eye[2] - 6, -195 - eye[1])) == pytest.approx(15, abs=0.1) and eye[1] < -250


def test_homography_hits_the_painted_circles(late):
    """The rings printed on the felt are where the homography says, in the picture itself."""
    film, truth = late
    for view, cam in ((film.over, "overhead"), (film.sidev, "side")):
        H = np.array(truth["cameras"][cam]["table_mm_to_px"])
        felt = np.zeros(view.clean.shape, np.uint8)
        view.develop(view.felt, [0, 0], [0, 0, *view.size], felt)
        a = np.linspace(0, 2 * np.pi, 60)

        def brightness(r):
            out = []
            for s in truth["layout"]["spots"]:
                for c in (s["bet"], s["payout"]):
                    q = np.stack([c["x"] + r * np.cos(a), c["y"] + r * np.sin(a), 0 * a + 1], 1) @ H.T
                    q = np.round(q[:, :2] / q[:, 2:] - 0.5).astype(int)
                    out.append(felt[q[:, 1], q[:, 0]].astype(float).mean())
            return np.array(out)
        on = brightness(40 - film.look["line_mm"] / 2)
        assert (on > brightness(33) + 15).all() and (on > brightness(47) + 15).all()


# truth against the picture

def test_boxes_hold_the_ink_they_name(late, deck):
    """Read every labeled index back from the noisy picture; each box must hold the right card's."""
    film, truth = late
    read = 0
    for i in np.linspace(60, film.frames * 0.8, 12).astype(int):
        over, _, frame = film.exposed(int(i))
        for cls, x, y, w, h, vis in frame["boxes"]:
            part = over[max(int(y) - 2, 0):int(y + h) + 3, max(int(x) - 2, 0):int(x + w) + 3]
            if cls >= 52:
                color = {53: 2, 54: 1}.get(cls)
                if color is not None and vis > 0.9:
                    mid = part.reshape(-1, 3).astype(float).mean(0)
                    assert mid.argmax() == color
                continue
            if vis < 0.98:
                continue
            x0, y0 = round(x) - 5, round(y) - 5
            gray = over[y0:y0 + round(h) + 10, x0:x0 + round(w) + 10].min(2).astype(np.float32)
            best = np.zeros((52, 3))
            for k in range(1, 52):                              # card 0 is a plain black box
                face = cv2.resize(deck["faces"][k][15:81, 15:46].min(2), (round(w), round(h)),
                                  interpolation=cv2.INTER_AREA).astype(np.float32)
                for v in (face, face[::-1, ::-1].copy()):
                    _, score, _, at = cv2.minMaxLoc(cv2.matchTemplate(gray, v, cv2.TM_CCOEFF_NORMED))
                    best[k] = max(tuple(best[k]), (score, *at))
            if cls == 0:
                continue
            others = np.delete(best[:, 0], [cls, _half_turn(cls)])
            assert best[cls, 0] > 0.8 and best[cls, 0] > others.max(), (i, cls)
            assert np.abs(best[cls, 1:] - 5).max() <= 1         # and the box is where the ink is
            read += 1
    assert read >= 15


@pytest.mark.parametrize("cheat, who", [("late_chip_added", {"dealer"}), ("card_swap", {"dealer", "player"})])
def test_arm_discs_cover_the_arm(deck, cheat, who):
    """Every overhead frame of a clip: the discs, put on the table plane, hide what the arm hides."""
    film = F.Film(PER_CHEAT[cheat], cheat, deck, pictures=False)
    truth = summary(film.seed, cheat, deck)
    cam, a = film.over_cam, np.linspace(0, 2 * np.pi, 48, endpoint=False)
    H = np.array(truth["cameras"]["overhead"]["table_mm_to_px"])
    worst, extra, frames, people = 1.0, 0.0, 0, set()
    for f in truth["frames"]:
        arm, hand, discs = (np.zeros(cam.size[::-1], np.uint8) for _ in range(3))
        for m in film.round.moves:
            if m.active(f["i"] / F.FPS):
                parts = m.parts(f["i"] / F.FPS)
                for k, (_, balls) in enumerate(parts):
                    R._poly(arm if k >= len(parts) - 2 else hand, F._hull(cam, balls), 1, aa=False)
        for h in f["hands"]:
            assert h["kind"] in ("hand", "arm")
            if h["kind"] == "arm":
                q = np.stack([h["x"] + h["r"] * np.cos(a), h["y"] + h["r"] * np.sin(a), 0 * a + 1], 1) @ H.T
                R._poly(discs, q[:, :2] / q[:, 2:], 1, aa=False)
                people.add(h["who"].rstrip("123"))
        if not arm.any():
            assert not discs.any()
            continue
        frames += 1
        if arm.sum() > 2000:                                    # a sliver at the edge says little
            worst = min(worst, (arm & discs).sum() / arm.sum())
            extra = max(extra, cv2.distanceTransform(discs & ~arm & 1, cv2.DIST_L2, 5).max())
    print(f"{frames} frames with an arm, worst cover {worst:.4f}, deepest outside the arm {extra:.1f} px")
    assert frames > 100 and people == who
    assert worst >= 0.95 and extra <= 3          # 3 px is 1.4 mm


def test_same_labels_as_the_stills(late, deck):
    """A frame at rest gets the boxes compose.labels gives the same scene."""
    film, truth = late
    i = next(f["i"] for f in truth["frames"] if not f["hands"] and len(f["cards"]) >= 3 and f["stacks"])
    frame = film.shot(i)[2]
    sc = R.Scene(film.over_cam, np.random.default_rng(0), deck, film.style, 1.5)
    cards = [R.Card(c["x"], c["y"], c["rot"], C.CLASSES.index(c["face"]) if c["face"] != "back" else -1)
             for c in frame["cards"]]
    stacks = [R.Stack(s["x"], s["y"], s["chips"]) for s in frame["stacks"]]
    C.draw_world(sc, np.random.default_rng(0), cards, stacks, [])
    want = sorted(C.labels(sc, cards, stacks, deck["boxes"], film.over_cam.size, 1.5))
    got = sorted(frame["boxes"])
    assert [b[0] for b in got] == [b[0] for b in want]
    assert np.allclose([b[1:5] for b in got], [b[1:5] for b in want], atol=0.5)


@pytest.mark.parametrize("cheat, half", [("late_chip_added", 0), ("card_swap", 1)])
def test_event_changes_the_right_spot(deck, cheat, half):
    film = F.Film(PER_CHEAT[cheat], cheat, deck)
    event = summary(film.seed, cheat, deck)["cheat"]
    assert event["t_before"] < event["t_hand_acts"] <= event["t_event"] < event["t_before"] + 4
    before, after = (film.shot(event[k]) for k in ("frame_before", "frame"))
    move = film.round.watch[0]
    for view, a, b in ((film.over, before[0], after[0]), (film.sidev, before[1], after[1])):
        diff = np.abs(a.astype(int) - b).max(2) > 25
        x, y = view.cam0.project([*move.target, 5.0])
        w = (46 if cheat == "late_chip_added" else 90) * view.cam0.f / (700 if view is film.over else 1100)
        box = diff[int(max(y - w, 0)):int(y + w), int(max(x - w, 0)):int(x + w)]
        assert box.sum() > 60                                   # it changed here
        for s in film.round.layout.spots:                       # and at no other bet circle
            if s.number != event["spot"]:
                cx, cy = view.cam0.project([s.bet.x, s.bet.y, 5.0])
                assert diff[int(cy - 20):int(cy + 20), int(cx - 20):int(cx + 20)].mean() < 0.02


# repeatable, continuous

def test_same_seed_same_frames(late, deck):
    """Two films made apart agree, whether a frame is reached in order or straight away."""
    film, truth = late
    act = round(truth["cheat"]["t_hand_acts"] * F.FPS)
    other = F.Film(film.seed, film.cheat, deck)
    for i in range(act - 14, act + 14):
        walked = film.exposed(i)
        if i % 9 == 0:
            straight = F.Film(film.seed, film.cheat, deck).exposed(i)
            assert (walked[0] == straight[0]).all() and (walked[1] == straight[1]).all()
            assert walked[2] == straight[2] == truth["frames"][i]
        second = other.exposed(i)
        assert (walked[0] == second[0]).all() and (walked[1] == second[1]).all()
    assert (film.exposed(5)[0] != film.exposed(6)[0]).mean() > 0.3          # the noise does change
    assert (F.Film(film.seed + 1, film.cheat, deck).exposed(5)[0] != film.exposed(5)[0]).any()


@pytest.mark.parametrize("cheat", [None, *sim.CHEATS])
def test_nothing_pops_or_jumps(deck, cheat):
    """Things come and go outside both pictures, and never move faster than a quick hand."""
    for seed in range(4):
        film = F.Film(seed, cheat, deck, pictures=False)
        cams, last, step = (film.over_cam, film.side_cam), {}, 1 / F.FPS
        for i in range(film.frames):
            now = {}
            for th in film.round.things:
                p = th.at(i * step)
                if p:
                    now[th.uid] = (*p[:4], th.turn(i * step))
            for m in film.round.moves:
                if m.active(i * step):
                    d, lift = m.offset(i * step)
                    now[id(m)] = (*(m.target + d), 0, lift, 0)
            for uid, p in now.items():
                if uid in last:
                    q = last[uid]
                    assert np.hypot(p[0] - q[0], p[1] - q[1]) < 125 and abs(p[3] - q[3]) < 16
                    assert abs(p[2] - q[2]) < 0.6 and abs(p[4] - q[4]) < 0.9
            for uid in set(now) ^ set(last):
                x, y = (now.get(uid) or last.get(uid))[:2]
                for cam in cams:
                    if (np.array([x, y, 0]) - cam.eye) @ cam.R[2] < F.NEAR:
                        continue
                    u, v = cam.project([x, y, 40.0])
                    assert not (0 < u < cam.size[0] and 0 < v < cam.size[1])
            last = now
        for who in {m.who for m in film.round.moves}:
            for i in range(film.frames):
                assert sum(m.who == who and m.active(i * step) for m in film.round.moves) <= 2


# the ledger on perfect reads

@pytest.mark.parametrize("cheat", sim.CHEATS)
def test_ledger_catches_the_cheat(deck, cheat):
    truth = summary(PER_CHEAT[cheat], cheat, deck)
    passed, verdict, error, alerts = F.judge(truth)
    assert passed and verdict == "caught" and abs(error) <= 0.1
    assert [(a["type"], a["spot"]) for a in alerts] == [(sim.CHEATS[cheat], truth["cheat"]["spot"])]


@pytest.mark.parametrize("seed", [23, 32, 40])
def test_ledger_is_quiet_on_an_honest_round(deck, seed):
    truth = summary(seed, None, deck)
    assert truth["cheat"] is None and F.judge(truth) == (True, "honest", None, [])


def test_only_held_out_decks(tmp_path):
    np.savez(tmp_path / "train_000.npz", a=0)
    with pytest.raises(SystemExit):
        F.held_out_decks(tmp_path)
    np.savez(tmp_path / "knoll_000.npz", a=0)
    assert [p.stem for p in F.held_out_decks(tmp_path)] == ["knoll_000"]


@pytest.mark.parametrize("intra", [False, True])
def test_video_tags(tmp_path, intra):
    probe = Path(F.ffmpeg_path()).with_name("ffprobe")
    pipe = F.encoder(tmp_path / "a.mp4", (64, 48), 16, intra, "rendered")
    color = np.full((48, 64, 3), (40, 90, 200), np.uint8)
    for i in range(12):
        pipe.stdin.write(color.tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
    info = json.loads(subprocess.run([str(probe), "-v", "error", "-show_streams", "-show_frames", "-of", "json",
                                      str(tmp_path / "a.mp4")], capture_output=True, text=True, check=True).stdout)
    s = info["streams"][0]
    assert (s["codec_name"], s["pix_fmt"], s["avg_frame_rate"], s["color_range"]) == ("h264", "yuv420p", "30/1", "tv")
    assert s["color_space"] == s["color_primaries"] == s["color_transfer"] == "bt709"
    assert sum(f["key_frame"] for f in info["frames"]) == (12 if intra else 1)
