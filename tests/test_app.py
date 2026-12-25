"""The app on drawn input: geometry, crops, one alert per cheat, and the rewind."""
import json
import sys
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/app"), str(ROOT / "tests"), str(ROOT / "scripts")]
import make_replay as M  # noqa: E402  (also puts the table and tablegen folders on the path)
import observe  # noqa: E402
import picture  # noqa: E402
import rewind  # noqa: E402
import server  # noqa: E402
from ledger import palms  # noqa: E402

VIEWS = {"overhead": observe.View(M.homography(M.OVERHEAD), M.OVERHEAD.size),
         "side": observe.View(M.homography(M.SIDE), M.SIDE.size)}


class Drawn:
    """A source that draws its frames when asked. Small pictures keep the tests quick."""
    fps, label, note = 30, "Test", None
    views = VIEWS

    def __init__(self, cheats, seed, blocked=()):
        self.scenes, self.planted = M.film(cheats, seed, blocked)
        self.truths = server.read_truth({"classes": M.CLASSES, "frames": self.scenes})
        self.artist = M.Artist()

    def frames(self):
        for n, truth in enumerate(self.truths):
            top, side = self.artist.draw(self.scenes[n])
            yield server.Frame(n, n / self.fps, top, side, truth)


def play(cheats, seed, blocked=()):
    """The whole clip through the engine, at the clip's own clock. Returns the engine and its screens."""
    source = Drawn(cheats, seed, blocked)
    engine = server.Engine(source, observe.OracleModels(), fast=True, loop=False)
    screens = []
    for frame in source.frames():
        engine.process(frame, frame.t)
        screens.append((frame.t, *engine.screen(frame.t)))
    return engine, screens


@pytest.fixture(scope="module")
def late():
    return play(["late_chip_added"], 24)


# ---- geometry

TABLE_POINTS = [(-320, 115), (320, 115), (-350, -195), (350, -195), (0, 0), (60, -120)]


def worst_error(cam, click_noise_px):
    """Calibrate on six points, then compare 200 others all over the table with the true camera."""
    rng = np.random.default_rng(0)
    points = [[x, y, *(cam.project((x, y, 0)) + rng.normal(0, 1, 2) * click_noise_px)] for x, y in TABLE_POINTS]
    view = observe.View.from_points(points, cam.size)
    others = rng.uniform((-430, -240), (430, 240), (200, 2))
    there = max(np.hypot(*np.subtract(view.mm(*cam.project((x, y, 0))), (x, y))) for x, y in others)
    back = max(np.hypot(*np.subtract(view.mm(*view.px(x, y)), (x, y))) for x, y in others)
    return max(there, back)


@pytest.mark.parametrize("name", ["OVERHEAD", "SIDE"])
def test_homography_round_trip(name):
    worst = worst_error(getattr(M, name), 0)
    print(f"{name}: worst error {worst:.6f} mm")
    assert worst < 1.0


def test_focal_length_comes_out_of_the_homography():
    assert VIEWS["side"].pose()[0] == pytest.approx(M.SIDE.f, rel=1e-3)
    u, v, ppm = VIEWS["side"].project(120, -60, 8.25)
    assert (u, v) == pytest.approx(tuple(M.SIDE.project((120, -60, 8.25))), abs=0.05)


def test_a_shaky_click_costs_little():
    """0.3 pixels of click error. The low side view is the weak one: 1.02 mm at the table's edge."""
    top, side = worst_error(M.OVERHEAD, 0.3), worst_error(M.SIDE, 0.3)
    print(f"0.3 px of click error: overhead {top:.2f} mm, side {side:.2f} mm")
    assert top < 0.5 and side < 2.0


def test_bad_calibration_is_refused():
    with pytest.raises(ValueError, match="four or more"):
        observe.View.from_points([[0, 0, 1, 1]] * 3, (10, 10))
    circles = [[x, -195, *M.OVERHEAD.project((x, -195, 0))] for x in (-350, -250, -50, 50, 250, 350)]
    with pytest.raises(ValueError, match="one line"):
        observe.View.from_points(circles, (1920, 1080))


def test_board_boxes():
    box, = observe.boxes_from_board([["10H", 87.5, 0.5, 0.25, 0.01, 0.02]], (1920, 1080))
    assert (box.name, box.score) == ("10H", 0.875)
    assert box.center == pytest.approx((969.6, 280.8))


# ---- the stack crop

def test_crop_numbers_match_compose():
    import compose
    assert (observe.STACK_IN, observe.STACK_MM) == (compose.STACK_IN, compose.STACK_MM)
    assert observe.STACK_MID_MM == pytest.approx(5 * compose.R.CHIP_H / 2)
    assert observe.COLORS == tuple(compose.R.COLORS)


@pytest.mark.parametrize("elev, ppm", [(15, 1.4), (25, 2.2), (38, 3.1)])
def test_crop_framing_matches_compose(elev, ppm):
    """The same stack, once cut from a full side view by us, once framed as compose.stack_crop does."""
    import compose
    R = compose.R
    x, y, dist = 40.0, -60.0, 600.0
    e = np.radians(elev)
    eye = np.array([x, y, observe.STACK_MID_MM]) + dist * np.array([0, -np.cos(e), np.sin(e)])
    full = R.Camera(eye, (x, y, observe.STACK_MID_MM), ppm * dist, (1280, 720), up=(0, 0, 1))
    side = compose.STACK_MM * ppm                   # the four lines of stack_crop that frame it
    k = int(round(side))
    window = full.window(640 - side / 2, 360 - side / 2, k, k)

    def shot(cam):
        scene = R.Scene(cam, np.random.default_rng(3), None, R.ChipStyle(np.random.default_rng(6)), 2.0)
        scene.img[:] = (60, 90, 30)
        scene.stack(R.Stack(x, y, ["red", "green", "black"], jitter=[(0, 0, 0.3)] * 3))
        return cv2.resize(np.clip(scene.img, 0, 255).astype(np.uint8), cam.size, interpolation=cv2.INTER_AREA)
    view = observe.View(M.homography(full), full.size)
    left, top, size = observe.crop_window(view, x, y)
    assert size == k
    assert (left, top) == pytest.approx((640 - side / 2, 360 - side / 2), abs=0.05)
    ours = observe.stack_crop(shot(full), view, x, y).astype(float)
    theirs = cv2.resize(shot(window), (96, 96), interpolation=cv2.INTER_LINEAR).astype(float)
    difference = np.abs(ours - theirs).mean()
    shifted = np.abs(np.roll(ours, 2, 1) - theirs).mean()
    gray = [np.float32(cv2.cvtColor(np.uint8(i), cv2.COLOR_BGR2GRAY)) for i in (ours, theirs)]
    offset = np.hypot(*cv2.phaseCorrelate(*gray, cv2.createHanningWindow((96, 96), cv2.CV_32F))[0])
    print(f"{elev} degrees: offset {offset:.2f} of 96 pixels, mean difference {difference:.2f} of 255 "
          f"({shifted:.2f} when moved by 2 pixels)")
    assert offset < 0.5 and difference < shifted / 2


def test_stack_reader_below_its_level_is_not_sure():
    torch = pytest.importorskip("torch")
    from stack_net import decide
    logits = torch.zeros(4, 5, 4)
    logits[0, 0, 1] = logits[0, 1, 2] = 9.0         # red, green, then three empty slots
    logits[0, 2:, 0] = 9.0
    logits[1] = logits[0] * 0.2                     # the same, but weak
    logits[2, :, 0] = 9.0                           # sees no chip where the overhead camera saw one
    logits[3] = logits[0].flip(0)                   # a chip above an empty slot
    assert observe.chips_from_logits(decide, logits, 0.9) == [["red", "green"], None, None, None]


# ---- whole rounds

def test_late_chip_raises_one_alert_and_the_rewind_holds_the_moment(late):
    engine, screens = late
    truth, = engine.source.planted
    assert [(a["type"], a["spot"]) for a in engine.alerts] == [("late_bet", truth["spot"])]
    event = engine.alerts[0]
    print(f"t_event {event['t_event']:.3f}, truth {truth['t_event']:.3f}, raised {event['t_raised']:.3f}")
    assert abs(event["t_event"] - truth["t_event"]) <= 0.1
    clip = engine.director.last
    held = clip.shots[clip.hold]
    assert held.t == pytest.approx(event["t_event"], abs=1e-6)
    assert clip.shots[0].t == pytest.approx(event["t_event"] - 1.5, abs=0.04)
    # The held JPEG is the source's own frame, and not the one half a second before it.
    image, n = cv2.imdecode(np.frombuffer(held.jpeg, np.uint8), 1).astype(float), round(held.t * 30)
    off = {k: np.abs(image - engine.source.artist.draw(engine.source.scenes[k])[0]).mean() for k in range(n - 8, n + 9)}
    print("mean difference to the source's frames:", {k - n: round(float(v), 2) for k, v in off.items()})
    assert min(off, key=off.get) == n


def test_the_screen_goes_alert_rewind_hold_live(late):
    engine, screens = late
    raised = engine.alerts[0]["t_raised"]
    spans = {}
    for t, _, state in screens:
        if t >= raised:
            spans.setdefault(state["mode"], []).append(t - raised)
    assert list(spans) == ["alert", "rewind", "hold", "live"]
    assert spans["rewind"][0] == pytest.approx(rewind.FINISH_S, abs=0.05)
    assert spans["hold"][0] - spans["rewind"][0] == pytest.approx(rewind.LEAD_S / rewind.SPEED, abs=0.1)
    assert spans["live"][0] - spans["hold"][0] == pytest.approx(rewind.HOLD_S, abs=0.05)


def test_the_drawn_table_changes_at_the_moment(late):
    engine, _ = late
    clip = engine.director.last
    stacks = [next(s for s in shot.picture["stacks"] if (s["kind"], s["spot"]) == ("bet", 2)) for shot in clip.shots]
    assert [s["chips"] for s in stacks[:-1]] == [["red", "red"]] * (len(stacks) - 1)
    assert stacks[-1]["chips"] == ["red"] * 3 and stacks[-1]["late"] == [2]
    assert clip.words["title"] == "+1 red chip"
    assert clip.words["sentence"].startswith("Spot 2: a red chip arrived ")


def test_the_rewind_draws_every_card_the_camera_shows(late):
    engine, _ = late
    for shot in engine.director.last.shots:
        seen = {name for name, *_ in engine.source.truths[round(shot.t * 30)]["boxes"] if not name.startswith("chip")}
        assert seen <= {c["face"] for c in shot.picture["cards"]}


def test_replay_and_back_to_live(late):
    engine, _ = late
    engine.actions.append("replay")
    assert engine.screen(1000.0)[1]["mode"] == "rewind"
    engine.actions.append("live")
    assert engine.screen(1000.1)[1]["mode"] == "live"


def test_an_honest_round_raises_no_alert():
    engine, screens = play([None], 4)
    assert engine.alerts == []
    assert {state["mode"] for _, _, state in screens} == {"live"}
    pays = {(s["result"], *s["pays"]) for _, _, state in screens for s in state["picture"]["spots"] if s["pays"]}
    print("payouts shown:", pays)
    assert pays


@pytest.mark.parametrize("cheat, seed, kind", [("card_swap", 1, "card_swap"), ("overpay", 2, "wrong_payout")])
def test_other_cheats(cheat, seed, kind):
    engine, _ = play([cheat], seed)
    truth, = engine.source.planted
    assert [(a["type"], a["spot"]) for a in engine.alerts] == [(kind, truth["spot"])]
    clip = engine.director.last
    assert clip.shots[clip.hold].t == pytest.approx(truth["t_event"], abs=0.1)
    print(clip.words)


def test_not_sure_is_shown_and_is_not_an_alert():
    engine, screens = play([None], 4, blocked=[(1, 0, 60), (2, 0, 60), (3, 0, 60)])
    notes = {state["picture"]["note"] for _, _, state in screens} - {None}
    print(notes)
    assert engine.alerts == [] and any("can't be read" in n for n in notes)


def test_an_arm_in_the_truth_stays_an_arm():
    """The ledger lets a hand move chips and cards; an arm only hides them."""
    hands = [{"kind": "hand", "who": "dealer", "x": 1, "y": 2, "r": 60}, {"kind": "arm", "who": "dealer", "x": 3, "y": 4, "r": 30},
             {"x": 5, "y": 6, "r": 70}]
    frame, = server.read_truth({"classes": M.CLASSES, "frames": [{"boxes": [], "stacks": [], "hands": hands}]})
    assert frame["hands"] == [{"kind": "hand", "x": 1, "y": 2, "r": 60}, {"kind": "arm", "x": 3, "y": 4, "r": 30},
                              {"x": 5, "y": 6, "r": 70}]
    assert [h["x"] for h in palms(frame["hands"])] == [1, 5]


# ---- words and web

def test_chips_in_words():
    said = [picture.chip_words(c) for c in (["red"], ["red", "red"], ["red", "green"], ["red", "green", "green"], ["red", "red", "green"])]
    assert said == ["a red chip", "two red chips", "a red and a green chip", "a red and two green chips", "two red and a green chip"]


def test_words_name_a_spot_and_an_object():
    base = {"spot": 1, "t_event": 5.0, "t_raised": 6.0}
    bet = {"object": "bet", "old": ["red"], "new": [], "old_value": 5, "new_value": 0}
    pay = {"object": "payout", "problem": "underpaid", "result": "blackjack", "paid": 5, "expected": [20, 25]}
    said = [picture.describe({**base, **e}, 3.0)["sentence"] for e in (
        {"type": "late_bet", "detail": bet}, {"type": "wrong_payout", "detail": pay},
        {"type": "card_swap", "spot": "dealer", "detail": {"object": "card", "old": "9S", "new": "KH"}})]
    assert said == ["Spot 1: a red chip left 2.0 s after the first card",
                    "Spot 1: a blackjack should pay 20 or 25, but 5 came",
                    "Dealer cards: the 9 of spades became the king of hearts"]


def test_server_streams_files_frames_and_state(tmp_path):
    M.write(tmp_path, [None], 4, scale=1 / 3, limit_s=1.5)
    engine = server.Engine(server.Replay(tmp_path), observe.OracleModels(), fast=True)
    web = server.serve(engine, 0)
    threading.Thread(target=engine.run, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{web.server_address[1]}"
        assert b"stage" in urllib.request.urlopen(url, timeout=5).read()
        for bad in ("/../scripts/app/server.py", "/nothing.js"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(url + bad, timeout=5)
        events = urllib.request.urlopen(url + "/events", timeout=5)
        state = json.loads(events.readline()[6:])
        assert state["mode"] == "live" and "Test input: known answers" in state["notes"]
        stream = urllib.request.urlopen(url + "/stream.mjpg", timeout=5)
        assert stream.readline() == b"--frame\r\n"
        assert stream.readline() == b"Content-Type: image/jpeg\r\n"
        size = int(stream.readline().split()[1])
        stream.readline()
        assert cv2.imdecode(np.frombuffer(stream.read(size), np.uint8), 1).shape == (360, 640, 3)
    finally:
        engine.stopping = True
        web.shutdown()
        web.server_close()


def test_close_ups_show_the_object_without_a_hand():
    buffer = rewind.Buffer()
    for i in range(30):
        over = [{"kind": "hand", "x": 0, "y": 0, "r": 50}] if 10 <= i < 20 else []
        buffer.add(rewind.Shot(i / 10, b"", {}, b"", over))
    assert buffer.clear(1.5, 20, 0, 60, 3.0).t == pytest.approx(0.9)      # the last one before the hand came
    assert buffer.clear(1.5, 400, 0, 60, 3.0).t == pytest.approx(1.5)     # that hand is elsewhere
    assert buffer.clear(1.5, 20, 0, 60, 0.3).t == pytest.approx(1.5)      # none in reach: the moment itself


@pytest.mark.parametrize("cheat, seed", [("late_chip_added", 24), ("card_swap", 24)])
def test_an_alert_has_two_close_ups(cheat, seed):
    engine, _ = play([cheat], seed)
    clip = engine.director.last
    before, after = clip.close
    assert before[0] != after[0]
    a, b = (cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).astype(float) for _, jpeg in clip.close)
    assert a.shape == b.shape == (server.CLOSE_PX[1], server.CLOSE_PX[0], 3)
    assert np.abs(a - b).mean() > 1                                        # the object did change
