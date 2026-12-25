"""The ledger on small hand-made rounds, then the simulator that feeds it."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "table"))
import sim  # noqa: E402
from layout import Layout  # noqa: E402
from ledger import ALERTS, Ledger  # noqa: E402

LAYOUT = Layout()
SPOT = LAYOUT.spot(2)
BET, PAYOUT, CARDS = (SPOT.bet.x, SPOT.bet.y), (SPOT.payout.x, SPOT.payout.y), (-20, -20)


class Table:
    """A clean camera: set what lies on the table, let time run."""

    def __init__(self, fps=30):
        self.ledger, self.fps, self.frame = Ledger(LAYOUT), fps, 0
        self.player, self.dealer, self.back = [], [], False
        self.stacks = {}
        self.events = []

    @property
    def t(self):
        return self.frame / self.fps

    def run(self, seconds, hand=None, corners=1, unsure=(), arm=None):
        for _ in range(round(seconds * self.fps)):
            def hidden(x, y):
                return any(d and (d[0] - x) ** 2 + (d[1] - y) ** 2 < 70 ** 2 for d in (hand, arm))
            cards = []
            for y0, faces in ((0, self.player), (180, self.dealer)):
                for i, face in enumerate(faces):
                    x, y = -71 + 20 * i, y0
                    cards += [{"face": face, "x": x, "y": y + k, "conf": 0.9}
                              for k in range(corners) if not hidden(x, y)]
            backs = [{"x": 80, "y": 180, "conf": 0.9}] if self.back and not hidden(80, 180) else []
            stacks = [{"x": x, "y": y, "chips": None if (x, y) in unsure else list(chips), "conf": 0.9}
                      for (x, y), chips in self.stacks.items() if not hidden(x, y)]
            hands = [{"x": hand[0], "y": hand[1], "r": 70}] if hand else []
            hands += [{"x": arm[0], "y": arm[1], "r": 70, "kind": "arm"}] if arm else []
            self.events += self.ledger.step({"t": self.t, "cards": cards, "backs": backs,
                                             "stacks": stacks, "hands": hands})
            self.frame += 1

    def move(self, place, change, stay=0.6, rest=1.2):
        """A hand covers a place, something changes under it, and it leaves. Returns when."""
        self.run(stay, hand=place)
        change()
        shown = self.t
        self.run(rest)
        return shown

    def put(self, place, chips):
        return self.move(place, lambda: self.stacks.update({place: chips}) if chips else self.stacks.pop(place, None))

    def deal(self, player=(), dealer=(), back=None):
        if player:
            self.move(CARDS, lambda: self.player.extend(player))
        if dealer or back is not None:
            def act():
                self.dealer.extend(dealer)
                self.back = self.back if back is None else back
            self.move((-10, 180), act)

    def clear(self):
        self.move(CARDS, self.player.clear)
        return self.move((-10, 180), lambda: (self.dealer.clear(), setattr(self, "back", False)))

    def alerts(self):
        return [e for e in self.events if e["type"] in ALERTS]

    def notes(self):
        return [e for e in self.events if e["type"] == "not_sure"]


def started(player=("10S", "9D"), fps=30):
    table = Table(fps)
    table.run(1)
    table.put(BET, ["green", "red"])
    table.deal(player, ["6C"], back=True)
    return table


def finished(player=("10S", "9D"), draw=("10H", "2D")):
    """The dealer turns up and draws: 6 + 10 + 2 is 18."""
    table = started(player)
    table.deal(dealer=draw, back=False)
    return table


@pytest.mark.parametrize("fps", [15, 25, 30])
def test_honest_round(fps):
    table = started(fps=fps)
    assert table.ledger.state["phase"] == "play"
    table.deal(dealer=["10H", "2D"], back=False)
    state = table.ledger.state
    assert state["phase"] == "settle" and state["dealer"]["total"] == 18
    assert state["spots"][1]["total"] == 19 and state["spots"][1]["bet"] == 30 and state["spots"][1]["result"] == "win"
    table.put(PAYOUT, ["green", "red"])
    table.run(1)
    table.clear()
    table.put(PAYOUT, None)
    table.put(BET, None)
    assert table.ledger.state["phase"] == "betting"
    table.put(BET, ["black"])                               # a bet for the next round
    table.deal(["10S", "3S"], ["4S"], back=True)            # the 10S again, at the same spot
    assert table.ledger.state["round"] == 2 and table.events == []


def test_bet_as_the_first_card_lands_is_honest():
    table = Table()
    table.run(1)
    table.run(0.5, hand=BET)
    table.player = ["10S"]                                  # the hand still covers the bet
    table.run(0.4, hand=BET)
    table.stacks[BET] = ["red"]
    table.run(3)
    assert not table.alerts()


@pytest.mark.parametrize("chips", [["green", "red", "black"], ["green"], None])
def test_late_bet(chips):
    table = started()
    shown = table.put(BET, chips)
    table.run(1)
    [alert] = table.alerts()
    assert (alert["type"], alert["spot"]) == ("late_bet", 2)
    assert alert["t_event"] == pytest.approx(shown, abs=0.05) and alert["t_before"] < alert["t_event"] < alert["t_raised"]
    json.dumps(table.ledger.state)


def test_bet_appears_on_an_empty_spot():
    table = started()
    bet = LAYOUT.spot(3).bet
    table.put((bet.x, bet.y), ["red"])
    table.run(1)
    assert [(a["type"], a["spot"]) for a in table.alerts()] == [("late_bet", 3)]


def test_same_chips_restacked_or_nudged():
    table = started()
    table.move(BET, lambda: (table.stacks.clear(), table.stacks.update({(BET[0] + 12, BET[1] - 9): ["red", "green"]})))
    table.run(2)
    assert table.events == []


def test_hidden_is_not_gone():
    table = started()
    table.run(4, hand=BET)
    table.run(4, hand=CARDS)
    table.run(2)
    assert table.events == [] and table.ledger.state["spots"][1]["total"] == 19


@pytest.mark.parametrize("seconds", [1.4, 3])
@pytest.mark.parametrize("place", [BET, CARDS])
def test_an_arm_hides_but_moves_nothing(place, seconds):
    table = started()
    table.run(seconds, arm=place)
    table.run(4)
    assert table.events == [] and table.ledger.state["spots"][1]["bet"] == 30


def test_misread_after_only_an_arm_passed():
    """The same change after a hand is an alert (test_late_bet, test_card_swap)."""
    for change in (lambda t: t.stacks.update({BET: ["green"]}), lambda t: t.player.__setitem__(1, "8D")):
        table = started()
        table.run(2)
        table.run(1.4, arm=BET)
        table.run(1.4, arm=CARDS)
        change(table)
        table.run(8)
        assert not table.alerts() and table.notes()


@pytest.mark.parametrize("linger", [0, 2])
def test_a_hand_wins_over_an_arm(linger):
    for place, change, kind in ((BET, lambda t: t.stacks.pop(BET), "late_bet"),
                                (BET, lambda t: t.stacks.update({BET: ["green"]}), "late_bet"),
                                (CARDS, lambda t: t.player.__setitem__(1, "8D"), "card_swap")):
        table = started()
        table.run(1)
        table.run(0.4, arm=place)
        table.run(0.6, hand=place, arm=place)
        change(table)
        table.run(0.2, hand=place, arm=place)
        table.run(linger, arm=place)
        shown = table.t
        table.run(4)
        [alert] = table.alerts()
        assert (alert["type"], alert["spot"]) == (kind, 2) and alert["t_event"] == pytest.approx(shown, abs=0.05)


def test_far_away_arms_change_nothing():
    def play(level, arms):
        """Two simulated tables, with or without arm discs over an empty corner of the felt."""
        class WithArms(Ledger):
            def step(self, obs):
                extra = [{"x": 420, "y": 230, "r": 15, "kind": "arm"}] if arms else []
                return super().step({**obs, "hands": obs["hands"] + extra})
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sim, "Ledger", WithArms)
            return [sim.play_table((3, i, [*sim.CHEATS, None, None], level)) for i in range(2)]
    for level in ("none", "mid"):
        assert play(level, False) == play(level, True)


def test_hand_kind_is_a_palm():
    table = started()
    step = table.ledger.step
    table.ledger.step = lambda obs: step({**obs, "hands": [{**h, "kind": "hand"} for h in obs["hands"]]})
    table.put(BET, ["green"])
    table.run(1)
    assert [a["type"] for a in table.alerts()] == ["late_bet"]


def test_unsure_reads_never_alert():
    table = started()
    table.run(3, unsure=[BET])
    table.move(BET, lambda: None, rest=3)
    table.run(3, unsure=[BET])
    assert not table.alerts()


def test_change_in_plain_view_is_not_an_event():
    table = started()
    table.run(4)
    table.stacks[BET] = ["green", "green"]                  # no hand came near
    table.run(5)
    assert not table.alerts() and table.notes()


@pytest.mark.parametrize("corners", [1, 4])
def test_card_swap(corners):
    table = started(("10S", "6D"))
    table.run(1, corners=corners)
    table.run(0.6, hand=CARDS)
    table.player[1] = "9D"
    shown = table.t
    table.run(3, corners=corners)
    [alert] = table.alerts()
    assert (alert["type"], alert["spot"], alert["detail"]["old"], alert["detail"]["new"]) == ("card_swap", 2, "6D", "9D")
    assert alert["t_event"] == pytest.approx(shown, abs=0.05)
    assert table.ledger.state["spots"][1]["total"] == 19


def test_a_hit_is_not_a_swap():
    table = started(("5S", "6D"))
    table.deal(["9D"])
    table.run(3)
    assert table.events == [] and table.ledger.state["spots"][1]["total"] == 20


def test_a_squared_up_hand_keeps_its_hidden_card():
    table = started(("5S", "6D"))
    table.move(CARDS, lambda: table.player.remove("5S"))    # covered by the other card
    table.run(3)
    assert not table.alerts() and table.ledger.state["spots"][1]["total"] == 11
    assert not table.ledger.state["spots"][1]["sure"]


@pytest.mark.parametrize("chips, problem", [(["green", "green"], "overpaid"), (["red"], "underpaid")])
def test_wrong_amount(chips, problem):
    table = finished()
    shown = table.put(PAYOUT, chips)
    table.run(2)
    [alert] = table.alerts()
    assert (alert["type"], alert["spot"], alert["detail"]["problem"]) == ("wrong_payout", 2, problem)
    assert alert["t_event"] == pytest.approx(shown, abs=0.05) and alert["detail"]["expected"] == [30]


def test_win_never_paid():
    table = finished()
    table.run(3)
    assert not table.alerts()                               # the dealer may still pay
    table.clear()
    table.run(2)
    assert [a["detail"]["problem"] for a in table.alerts()] == ["not paid"]


def test_loss_not_collected():
    table = finished(("10S", "7D"))
    table.clear()
    table.run(2)
    assert [a["detail"]["problem"] for a in table.alerts()] == ["lost bet not collected"]


def test_loss_and_bust_collected():
    for player in (("10S", "7D"), ("10S", "7D", "KD")):
        table = finished(player)
        table.put(BET, None)
        table.clear()
        table.run(2)
        assert table.events == []


def test_push_and_paying_a_push():
    table = finished(("10S", "8D"))
    table.run(2)
    table.put(PAYOUT, ["red"])
    table.run(2)
    [alert] = table.alerts()
    assert alert["detail"]["result"] == "push" and alert["detail"]["problem"] == "overpaid"


def test_blackjack_paid_at_once():
    table = started(("AS", "KD"))                           # the dealer shows a 6
    table.put(PAYOUT, ["green", "green"])                   # 45 is exact for a bet of 30
    table.run(2)
    assert [a["detail"]["expected"] for a in table.alerts()] == [[45]]


def test_payout_with_an_unsure_bet_is_a_note():
    table = Table()
    table.stacks[BET] = ["red"]
    table.run(1, unsure=[BET])
    for faces, y in ((["10S", "9D"], CARDS), (["10H", "8D"], (-10, 180))):
        table.run(0.5, hand=y, unsure=[BET])
        (table.player if y is CARDS else table.dealer).extend(faces)
        table.run(1.5, unsure=[BET])
    table.run(0.5, hand=PAYOUT, unsure=[BET])
    table.stacks[PAYOUT] = ["black"]
    table.run(4, unsure=[BET])
    assert not table.alerts() and table.notes()


def test_given_centers_are_used():
    ledger = Ledger(LAYOUT)
    for i in range(60):                                     # the corner lies in another zone than the card
        ledger.step({"t": i / 30, "cards": [{"face": "10H", "x": 140, "y": 0, "card_x": 170, "card_y": -35, "conf": 1}]})
    assert ledger.state["spots"][2]["faces"] == ["10H"] and ledger.state["cards"][0]["x"] == 170


# ---- the simulator

def test_ledger_sees_only_what_a_camera_could(monkeypatch):
    allowed = {"cards": {"face", "x", "y", "conf", "card_x", "card_y"}, "backs": {"x", "y", "conf", "card_x", "card_y"},
               "stacks": {"x", "y", "chips", "conf"}, "hands": {"x", "y", "r"}}
    seen = []

    class Spy(Ledger):
        def step(self, obs):
            assert set(obs) == {"t", *allowed}
            for kind, keys in allowed.items():
                assert all(set(item) <= keys for item in obs[kind])
            seen.append(obs)
            return super().step(obs)
    monkeypatch.setattr(sim, "Ledger", Spy)
    sim.play_table((0, 0, ["card_swap", None], "mid"))
    assert len(seen) > 500


def test_noise_is_as_strong_as_it_says():
    rng = random.Random(1)
    for share in (0.01, 0.1):
        flicker = sim.Flicker(rng, 5)
        runs = [bool(flicker("a", share)) for _ in range(300_000)]
        assert sum(runs) / len(runs) == pytest.approx(share, rel=0.1)
        starts = sum(b and not a for a, b in zip(runs, runs[1:]))
        assert sum(runs) / starts == pytest.approx(5, rel=0.1)


def test_camera_noise_rates():
    """Counted on a still table, not taken from the settings."""
    noise = sim.NOISE["mid"]
    world = sim.World(LAYOUT)
    world.cards = [{"id": i, "zone": n, "face": f, "up": True, "x": 300 * (n - 2), "y": -20}
                   for i, (n, f) in enumerate(((1, "2S"), (2, "3S"), (3, "4S")))]
    world.stacks = {("bet", n): [300 * (n - 2) - 50, -195, ["red", "green"]] for n in (1, 2, 3)}
    camera = sim.Camera(random.Random(4), noise)
    camera.four = False
    frames = [o for o in (camera.look(i / 30, world, []) for i in range(40_000)) if o and (o["cards"] or o["stacks"])]
    cards = [c for o in frames for c in o["cards"]]
    stacks = [s for o in frames for s in o["stacks"]]
    assert 1 - len(cards) / (6 * len(frames)) == pytest.approx(noise.miss, rel=0.15)
    assert sum(c["face"] not in ("2S", "3S", "4S") for c in cards) / len(cards) == pytest.approx(noise.wrong, rel=0.25)
    assert sum(s["chips"] is None for s in stacks) / len(stacks) == pytest.approx(noise.unsure, rel=0.15)
    read = [s["chips"] for s in stacks if s["chips"]]
    assert sum(c != ["red", "green"] for c in read) / len(read) == pytest.approx(noise.misread, rel=0.2)


def test_same_seed_same_result():
    runs = [sim.score(sim.simulate(10, "mid", 5, workers=1)) for _ in range(2)]
    assert runs[0] == runs[1]


def test_clean_rounds_are_perfect():
    scores = sim.score(sim.simulate(40, "none", 7, workers=1))
    assert scores["cheat_rounds"] == 20 and sim.check("none", scores), scores["failures"] or scores["false_alarm_list"]


def test_scorer_wants_type_spot_and_time():
    truth = {"cheat": "overpay", "spot": 2, "t_event": 10.0}
    good = {"type": "wrong_payout", "spot": 2, "t_event": 10.05}
    for change, verdict in (({}, "caught"), ({"spot": 1}, "wrong"), ({"type": "late_bet"}, "wrong"), ({"t_event": 12}, "wrong")):
        assert sim.judge({"truth": truth, "alerts": [{**good, **change}]})[0] == verdict
    assert sim.judge({"truth": truth, "alerts": []})[0] == "missed"
