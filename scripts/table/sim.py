"""Simulated blackjack rounds that test the ledger. Every number it writes is SIMULATED.

    python scripts/table/sim.py --rounds 200 --noise low --seed 0 --out results/ledger_sim_low.json

Half the rounds are honest, half hide one cheat. The ledger gets only what a camera could report:
printed corners, backs, chip stacks and hand discs, with noise. What really happened goes to the
scorer. Tune on seeds 0 to 99, report on --seed 1000.
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

from layout import Layout
from ledger import ALERTS, Config, Ledger
from rules import (CHIP_VALUES, DECK, card_value, chips_value, dealer_done, hand_total, is_blackjack,
                   is_bust, payout, result)

FPS = 30
CARD_W, CARD_H = 63, 88
CORNER = (26, 35)                   # a printed corner index, from the card's center
CHEATS = {"late_chip_added": "late_bet", "late_chip_removed": "late_bet", "card_swap": "card_swap",
          "overpay": "wrong_payout", "underpay": "wrong_payout", "loss_not_collected": "wrong_payout"}
ROUNDS_PER_TABLE = 10               # the ledger runs on through this many rounds
MATCH_S = 1.0                       # an alert further than this from the cheat does not count as caught


@dataclass
class Noise:
    """Chances are shares of reads. Errors come in runs (mean `run` frames), as real ones do."""
    miss: float = 0.0               # a visible card corner or back is not reported
    wrong: float = 0.0              # a corner reads as another face
    misread: float = 0.0            # a stack reads as other chips
    unsure: float = 0.0             # a stack reads as null
    jitter: float = 0.0             # mm, one standard deviation, on every position
    drop: float = 0.0               # a stack is not reported at all
    blank: float = 0.0              # whole frames lost or empty
    hand_miss: float = 0.0          # a hand is not reported
    hand_lag: int = 0               # hands are reported up to this many frames late
    run: float = 5.0


NOISE = {
    "none": Noise(),
    "low": Noise(0.02, 0.005, 0.01, 0.03, 1.5, 0.0, 0.0, 0.01, 1),
    "mid": Noise(0.10, 0.02, 0.04, 0.10, 3.0, 0.01, 0.005, 0.05, 3),
    "high": Noise(0.20, 0.05, 0.08, 0.20, 5.0, 0.03, 0.02, 0.10, 5),
}


# ---- the real table

class World:
    def __init__(self, layout):
        self.layout = layout
        self.cards = []             # {"id", "zone", "face", "up", "x", "y"}, bottom card first
        self.dealt = 0
        self.stacks = {}            # ("bet" or "payout", spot) -> [x, y, chips]
        self.watch = None           # (cheat, points, any or all): when does it come into view?

    def circle(self, kind, n):
        spot = self.layout.spot(n)
        return spot.bet if kind == "bet" else spot.payout

    def slot(self, zone, i):
        """Where card number i of a hand goes. A player's cards overlap, their left edge shows."""
        if zone == "dealer":
            return -100 + (70 if i else 0) + 40 * max(i - 1, 0), 180
        rect = self.layout.spot(zone).cards
        return (rect.x0 + rect.x1) / 2 - 45 + 20 * i, -35

    def hand(self, zone):
        return [c for c in self.cards if c["zone"] == zone]

    def visible_corners(self, four):
        """(card, corner number, x, y) of every printed corner no other card covers."""
        signs = ((-1, 1), (1, -1), (1, 1), (-1, -1))[:4 if four else 2]
        found = []
        for i, card in enumerate(self.cards):
            above = [c for c in self.cards[i + 1:] if c["zone"] == card["zone"]]
            spots = [(k, card["x"] + a * CORNER[0], card["y"] + b * CORNER[1])
                     for k, (a, b) in enumerate(signs)] if card["up"] else [(0, card["x"], card["y"])]
            for k, x, y in spots:
                if not any(abs(x - c["x"]) < CARD_W / 2 + 2 and abs(y - c["y"]) < CARD_H / 2 + 2 for c in above):
                    found.append((card, k, x, y))
        return found


@dataclass
class Visit:
    """A hand comes in, stays over a target while something is done, and leaves."""
    start: float
    target: tuple
    origin: tuple
    stay: float
    act: object                     # called with the world, halfway through the stay
    radius: float
    travel: float = 0.3

    @property
    def end(self):
        return self.start + self.stay + 2 * self.travel

    @property
    def act_time(self):
        return self.start + self.travel + self.stay / 2

    def position(self, t):
        if not self.start <= t <= self.end:
            return None
        near = min((t - self.start) / self.travel, (self.end - t) / self.travel, 1)
        return tuple(o + (p - o) * near for o, p in zip(self.origin, self.target))


# ---- one round, planned from start to end

def chips_for(value):
    chips = []
    for color, worth in sorted(CHIP_VALUES.items(), key=lambda item: -item[1]):
        chips += [color] * (value // worth)
        value %= worth
    return chips


class RoundPlan:
    """The hands' moves for one round, and the truth about its cheat. May fail: then plan again."""

    def __init__(self, rng, layout, start, riding, cheat):
        self.rng, self.layout, self.cheat, self.t = rng, layout, cheat, start
        self.visits = []
        self.truth = None
        self.odd_things = []            # honest but suspicious
        deck = list(DECK)
        rng.shuffle(deck)
        self.deck = deck
        self.spots = sorted(set(rng.sample((1, 2, 3), rng.choice((1, 2, 2, 3, 3)))) | set(riding))
        self.bets = {n: list(riding.get(n, ())) for n in self.spots}
        self.cards = {n: [] for n in self.spots}
        self.house = []
        self.decided = {}               # when a spot's bet may be touched by the dealer
        self.last_card = {}
        self.riding = {}
        self.ok = self.plan(riding)

    # -- moves

    def visit(self, start, zone, act, who="dealer", stay=None, offset=(0, 0)):
        x, y = self.where(zone)
        x, y = x + offset[0], y + offset[1]
        origin = (0.7 * x, 330) if who == "dealer" else (x + self.rng.uniform(-40, 40), -340)
        v = Visit(start, (x, y), origin, stay or self.rng.uniform(0.25, 0.5), act, self.rng.uniform(55, 75))
        self.visits.append(v)
        return v

    def where(self, zone):
        if zone == "dealer":
            return (-30, 180)
        kind, n = zone
        if kind == "cards":
            rect = self.layout.spot(n).cards
            return ((rect.x0 + rect.x1) / 2 - 30, -20)
        c = self.layout.spot(n).bet if kind == "bet" else self.layout.spot(n).payout
        return (c.x, c.y)

    def put_chips(self, start, kind, n, chips, who, watch=None, **more):
        dx, dy = self.rng.uniform(-10, 10), self.rng.uniform(-10, 10)
        chips = list(chips)

        def act(world):
            home = world.circle(kind, n)
            old = world.stacks.pop((kind, n), None)
            x, y = old[:2] if old else (home.x + dx, home.y + dy)
            if chips:
                world.stacks[kind, n] = [x, y, chips]
            if watch:
                world.watch = (watch, [(x, y)], all)
        return self.visit(start, (kind, n), act, who, **more)

    def deal(self, start, zone, face, up=True):
        jx, jy = self.rng.gauss(0, 2), self.rng.gauss(0, 2)
        n = len(self.house) if zone == "dealer" else len(self.cards[zone])

        def act(world):
            x, y = world.slot(zone, n)
            world.dealt += 1
            world.cards.append({"id": world.dealt, "zone": zone, "face": face, "up": up, "x": x + jx, "y": y + jy})
        x, y = World(self.layout).slot(zone, n)
        v = self.visit(start, "dealer" if zone == "dealer" else ("cards", zone), act)
        v.target = (x, y)
        (self.house if zone == "dealer" else self.cards[zone]).append(face)
        self.last_card[zone] = v.end
        return v

    def clear_cards(self, start, zone, watch=None):
        def act(world):
            gone = world.hand(zone)
            world.cards = [c for c in world.cards if c["zone"] != zone]
            if watch:
                world.watch = (watch, [(c["x"] - CORNER[0], c["y"] + CORNER[1]) for c in gone]
                               + [(gone[-1]["x"] + CORNER[0], gone[-1]["y"] - CORNER[1])], all)
        return self.visit(start, "dealer" if zone == "dealer" else ("cards", zone), act)

    # -- the round

    def plan(self, riding):
        rng = self.rng
        t = self.t + rng.uniform(0.6, 1.2)
        last_bet = None
        for n in self.spots:
            if n in riding:
                continue
            chips = self.random_bet()
            if len(chips) > 1 and rng.random() < 0.2:               # two goes, both in time
                t = self.put_chips(t, "bet", n, chips[:-1], "player").end + rng.uniform(0.1, 0.8)
            last_bet = self.put_chips(t, "bet", n, chips, "player")
            self.bets[n] = chips
            t += rng.uniform(0.5, 1.3)
        t = max(t, last_bet.end if last_bet else t) + rng.uniform(0.6, 1.5)
        if last_bet and rng.random() < 0.3:
            t = last_bet.act_time - rng.uniform(0.0, 0.4)           # the first card comes at once
            self.odd_things.append("bet just before the first card")
        first = None
        for lap in range(2):
            for zone in [*self.spots, "dealer"]:
                v = self.deal(t, zone, self.deck.pop(), up=not (zone == "dealer" and lap))
                first = first or v
                t += rng.uniform(0.7, 1.1)
        self.first_card = first.act_time
        if any(len(chips_for(p)) > 5 for n in self.spots for r in ("win", "blackjack")
               for p in payout(chips_value(self.bets[n]), r)):
            return False

        t += 0.3
        for n in self.spots:
            limit = rng.choice((14, 15, 16, 17))
            if is_blackjack(self.cards[n]):
                if card_value(self.house[0]) < 10 and rng.random() < 0.5 and self.cheat is None:
                    self.decided[n] = t
                    t = self.pay(t, n, "blackjack") + rng.uniform(0.3, 0.8)
                continue
            while hand_total(self.cards[n])[0] < limit:
                t += rng.uniform(0.2, 0.7)
                t = self.deal(t, n, self.deck.pop()).end
            if is_bust(self.cards[n]) and self.cheat != "loss_not_collected":
                self.decided[n] = t
                t = self.put_chips(t + rng.uniform(0.1, 0.6), "bet", n, (), "dealer").end
                if rng.random() < 0.5:
                    t = self.clear_cards(t + 0.2, n).end
                    self.decided[n] = "cleared"
            t += rng.uniform(0.2, 0.5)
        t = max(t, *self.last_card.values())
        self.playing = [n for n in self.spots if n not in self.decided and not is_bust(self.cards[n])]
        if self.cheat in ("late_chip_added", "late_chip_removed", "card_swap"):
            t += rng.uniform(0.5, 2.0)                              # time for a cheat after the last card
        if self.cheat == "late_chip_removed" and not self.late_chip(t, False):
            return False
        swap_house = self.cheat == "card_swap" and rng.random() < 0.15
        if self.cheat == "card_swap":
            if not self.swap(t, "dealer" if swap_house else None):
                return False
            t = max(t, self.cheat_end + (1.2 if swap_house else 0))
        self.odd_events(t)

        t = self.turn_up(t + rng.uniform(0.2, 0.6))
        live = any(not is_bust(c) and not is_blackjack(c) for c in self.cards.values())
        while live and not dealer_done(self.house):
            t = self.deal(t + rng.uniform(0.3, 0.7), "dealer", self.deck.pop()).end
        t = max(t + rng.uniform(0.5, 1.0), getattr(self, "cheat_end", 0) + 1.2)
        if self.cheat == "late_chip_added":
            if not self.late_chip(t, True):
                return False
            t = max(t, self.cheat_end + rng.uniform(1.2, 2.0))
        return self.settle(t)

    def random_bet(self):
        colors = self.rng.choice((("red",), ("red",), ("green",), ("black",), ("red", "green"), ("green", "black")))
        return sorted((self.rng.choice(colors) for _ in range(self.rng.randint(1, 5))), key=CHIP_VALUES.get, reverse=True)

    def turn_up(self, t):
        def act(world):
            next(c for c in world.cards if not c["up"])["up"] = True
        v = self.visit(t, "dealer", act)
        v.target = World(self.layout).slot("dealer", 1)
        return v.end

    def pay(self, t, n, outcome):
        """The dealer pays: right, too much or too little."""
        rng = self.rng
        fair = payout(chips_value(self.bets[n]), outcome)
        value, watch = rng.choice(fair), None
        if self.cheat in ("overpay", "underpay") and self.truth is None:
            sign = 1 if self.cheat == "overpay" else -1
            wrong = [value + sign * d for d in (5, 25, 50, 100)]
            wrong = [v for v in wrong if v not in fair and v >= 0 and len(chips_for(v)) <= 5]
            if not wrong:
                return None
            value, watch = rng.choice(wrong), self.cheat
            self.truth = {"cheat": self.cheat, "spot": n}
            if value == 0:
                self.unpaid = n
                return t
        chips = chips_for(value)
        if len(chips) > 1 and rng.random() < 0.2:
            t = self.put_chips(t, "payout", n, chips[:-1], "dealer").end + rng.uniform(0.1, 0.7)
            self.odd_things.append("payout in two goes")
        return self.put_chips(t, "payout", n, chips, "dealer", watch).end

    def settle(self, t):
        rng = self.rng
        self.unpaid = None
        results = {n: result(self.cards[n], self.house) for n in self.spots}
        order = [n for n in reversed(self.spots) if n not in self.decided]
        rng.shuffle(order) if self.cheat in ("overpay", "underpay", "loss_not_collected") else None
        won, kept = [n for n in self.decided if results[n] == "blackjack"], None
        for n in order:
            if results[n] in ("win", "blackjack"):
                t = self.pay(t, n, results[n])
                if t is None:
                    return False
                won.append(n)
            elif results[n] == "lose":
                if self.cheat == "loss_not_collected" and kept is None:
                    kept = n
                    self.truth = {"cheat": self.cheat, "spot": n}
                    continue
                if self.bets[n]:
                    t = self.put_chips(t, "bet", n, (), "dealer").end
            t += rng.uniform(0.1, 0.5)
        if self.cheat and self.truth is None:
            return False
        t += rng.uniform(0.8, 2.5)
        early = [n for n in won if n != self.unpaid and rng.random() < 0.3]
        for n in early:                                             # some take their winnings first
            t = self.take(t, n)
        for n in self.spots:
            if self.decided.get(n) != "cleared":
                late = self.cheat if n in (kept, self.unpaid) else None
                t = self.clear_cards(t, n, late).end + rng.uniform(0.0, 0.3)
        t = self.clear_cards(t, "dealer").end + rng.uniform(0.6, 1.5)
        for n in self.spots:
            if n not in early and (results[n] != "lose" or n == kept) and n not in self.riding:
                t = self.take(t, n, has_payout=n in won and n != self.unpaid)
        self.end = t
        return True

    def take(self, t, n, has_payout=True):
        """The player takes the winnings, and the bet too unless it rides into the next round."""
        rng = self.rng
        if has_payout:
            t = self.put_chips(t, "payout", n, (), "player").end + rng.uniform(0.0, 0.3)
        if self.bets[n] and rng.random() < 0.3:
            self.riding[n] = self.bets[n]
        elif self.bets[n]:
            t = self.put_chips(t, "bet", n, (), "player").end + rng.uniform(0.0, 0.3)
        return t

    # -- cheats, and honest things that look odd

    def late_chip(self, latest, added):
        """Somebody changes a bet after the first card and before `latest`."""
        rng = self.rng
        empty = [n for n in (1, 2, 3) if n not in self.spots]
        if added and empty and rng.random() < 0.1:
            n, chips = rng.choice(empty), self.random_bet()[:2]
        elif [n for n in self.playing if added or not is_blackjack(self.cards[n])]:
            n = rng.choice([n for n in self.playing if added or not is_blackjack(self.cards[n])])
            chips = list(self.bets[n])
            if added and len(chips) < 5:
                chips = chips + [rng.choice(list(CHIP_VALUES))]
            elif added:
                return False
            else:
                chips = chips[:rng.randrange(len(chips))]
        else:
            return False
        if n in self.spots and any(len(chips_for(p)) > 5 for r in ("win", "blackjack")
                                   for p in payout(chips_value(chips), r)):
            return False
        start = rng.uniform(self.first_card + 0.8, max(latest, self.first_card + 1.0))
        v = self.put_chips(start, "bet", n, chips, "player", self.cheat)
        self.truth = {"cheat": self.cheat, "spot": n, "old": self.bets.get(n, []), "new": chips}
        self.cheat_end = v.end
        if n in self.spots:
            self.bets[n] = chips
        else:
            self.put_chips(max(latest, v.end) + 5, "bet", n, (), "player")
        return True

    def swap(self, latest, zone):
        rng = self.rng
        if zone is None:
            zones = [n for n in self.playing if not is_blackjack(self.cards[n])]
            if not zones:
                return False
            zone = rng.choice(zones)
        cards = self.house if zone == "dealer" else self.cards[zone]
        i = 0 if zone == "dealer" else rng.randrange(len(cards))
        fits = [f for f in self.deck if f != cards[i]
                and hand_total(cards[:i] + [f] + cards[i + 1:])[0] <= (20 if len(cards) == 2 else 21)]
        if not fits:
            return False
        old, new = cards[i], rng.choice(fits)
        self.deck.remove(new)
        cards[i] = new
        far = rng.random() < 0.3
        dx, dy = (rng.uniform(-8, 8), rng.uniform(15, 35)) if far else (rng.gauss(0, 3), rng.gauss(0, 3))
        if zone != "dealer" and not far:
            dx = max(-5, min(5, dx))

        def act(world):
            card = next(c for c in world.cards if c["face"] == old)
            card.update(face=new, x=card["x"] + (0 if far else dx), y=card["y"] + dy)
            world.watch = ("card_swap", new, any)
        start = rng.uniform(self.last_card[zone] + 1.2, max(latest, self.last_card[zone] + 1.4))
        x, y = World(self.layout).slot(zone, i)
        v = self.visit(start, "dealer" if zone == "dealer" else ("cards", zone), act, "player", rng.uniform(0.3, 1.0))
        v.target = (x - 10, y + 15)
        self.truth = {"cheat": "card_swap", "spot": zone, "old": old, "new": new}
        self.cheat_end = v.end
        return True

    def odd_events(self, latest):
        """Honest moves that a jumpy ledger would flag."""
        rng = self.rng
        for n in self.playing:
            if rng.random() > 0.35:
                continue
            what = rng.choice(("nudged bet", "hand rests on the bet", "hand rests on the cards", "cards squared up"))
            if self.truth and self.truth["spot"] == n:
                continue
            self.odd_things.append(what)
            start = rng.uniform(self.last_card[n] + 0.1, max(latest - 1, self.last_card[n] + 0.3))
            dx, dy = rng.uniform(-12, 12), rng.uniform(-12, 12)

            def nudge(world, n=n, dx=dx, dy=dy):
                if ("bet", n) in world.stacks:
                    world.stacks["bet", n][0] += dx
                    world.stacks["bet", n][1] += dy

            def square(world, n=n, dx=dx, dy=dy):
                hand = world.hand(n)
                x0, y0 = hand[0]["x"], hand[0]["y"]
                for i, card in enumerate(hand):
                    card["x"], card["y"] = x0 + dx / 2 + 13 * i, y0 + dy / 2
            nothing = lambda world: None                                                    # noqa: E731
            if what == "nudged bet":
                self.visit(start, ("bet", n), nudge, "player")
            elif what == "cards squared up":
                self.visit(start, ("cards", n), square, "player", rng.uniform(0.4, 0.9))
            else:
                self.visit(start, ("bet" if "bet" in what else "cards", n), nothing, "player", 3.0)


# ---- the camera

class Flicker:
    """Errors that start with a chance and last a few frames, right on average."""

    def __init__(self, rng, run):
        self.rng, self.run = rng, run
        self.active = {}

    def __call__(self, key, share, value=lambda: True):
        """The running error for this key, or None."""
        if share <= 0:
            return None
        if key in self.active:
            if self.rng.random() < 1 / self.run:
                del self.active[key]
        elif self.rng.random() < share / (self.run * (1 - share)):
            self.active[key] = value()
        return self.active.get(key)


def misread_chips(rng, chips):
    """One chip too few, one too many, or one of another color."""
    chips = list(chips)
    kind = rng.choice(("fewer", "more", "color"))
    if kind == "fewer" and len(chips) > 1:
        chips.pop()
    elif kind == "more" and len(chips) < 5:
        chips.append(rng.choice(list(CHIP_VALUES)))
    else:
        i = rng.randrange(len(chips))
        chips[i] = rng.choice([c for c in CHIP_VALUES if c != chips[i]])
    return chips


class Camera:
    def __init__(self, rng, noise):
        self.rng, self.noise = rng, noise
        self.flicker = Flicker(rng, noise.run)
        self.four = rng.random() < 0.4              # some decks print all four corners
        self.gives_center = rng.random() < 0.5      # some readers also work out the card's center
        self.lag = rng.randint(0, noise.hand_lag)
        self.past_hands = deque(maxlen=self.lag + 1)

    def look(self, t, world, hands):
        """What the vision side would report for this frame. None: the frame was lost."""
        rng, noise, flicker = self.rng, self.noise, self.flicker
        self.past_hands.append(hands)
        blank = flicker("frame", noise.blank, lambda: rng.choice(("lost", "empty")))
        obs = {"t": t, "cards": [], "backs": [], "stacks": [], "hands": []}
        if blank:
            return None if blank == "lost" else obs

        def spot(x, y):
            return {"x": x + rng.gauss(0, noise.jitter), "y": y + rng.gauss(0, noise.jitter)}

        def hidden(x, y):
            return any(math.hypot(hx - x, hy - y) < r for hx, hy, r in hands)

        for card, k, x, y in world.visible_corners(self.four):
            if hidden(x, y) or flicker(("miss", card["id"], k), noise.miss):
                continue
            read = {**spot(x, y), "conf": rng.uniform(0.6, 0.99)}
            if self.gives_center:
                center = spot(card["x"], card["y"])
                read.update(card_x=center["x"], card_y=center["y"])
            if card["up"]:
                wrong = flicker(("wrong", card["id"], k), noise.wrong, lambda: rng.choice(DECK))
                if wrong:
                    read["conf"] = rng.uniform(0.4, 0.95)
                obs["cards"].append({"face": wrong or card["face"], **read})
            else:
                obs["backs"].append(read)
        for key, (x, y, chips) in world.stacks.items():
            if hidden(x, y) or flicker(("drop", key), noise.drop):
                continue
            read = flicker(("misread", key, tuple(chips)), noise.misread, lambda: misread_chips(rng, chips)) or chips
            if flicker(("unsure", key), noise.unsure):
                read = None
            obs["stacks"].append({**spot(x, y), "chips": read and list(read), "conf": rng.uniform(0.6, 0.99)})
        for i, (x, y, r) in enumerate(self.past_hands[0]):
            if not flicker(("hand", i), noise.hand_miss):
                obs["hands"].append({**spot(x, y), "r": r + rng.gauss(0, noise.jitter)})
        return obs


def in_view(world, hands, four):
    """Has the watched change come out from under the hands?"""
    _, points, how = world.watch
    if isinstance(points, str):                     # a card's face: any of its corners will do
        points = [(x, y) for card, _, x, y in world.visible_corners(four) if card["face"] == points]
        if not points:
            return False
    return how(all(math.hypot(hx - x, hy - y) >= r for hx, hy, r in hands) for x, y in points)


# ---- playing and scoring

def play_table(job):
    """Ten rounds at one table, watched by one ledger. Returns a record per round."""
    seed, table, cheats, level = job
    rng = random.Random(f"{seed}/{table}")          # the same rounds at every noise level
    camera = Camera(random.Random(f"{seed}/{table}/{level}"), NOISE[level])
    layout = Layout()
    world, ledger = World(layout), Ledger(layout)
    visits, records, riding, t = [], [], {}, 0.5
    for i, cheat in enumerate(cheats):
        while True:
            plan = RoundPlan(rng, layout, t, riding, cheat)
            if plan.ok:
                break
            if rng.random() < 0.05 and riding:      # this bet can't host the cheat: it is taken back
                t = max(t, *(plan.put_chips(t, "bet", n, (), "player").end for n in riding))
                visits += plan.visits[-len(riding):]
                riding = {}
        visits += plan.visits
        records.append({"table": table, "round": i + 1, "start": t, "end": plan.end, "cheat": cheat,
                        "truth": plan.truth, "odd": plan.odd_things, "alerts": [], "notes": []})
        t, riding = plan.end, plan.riding
    todo = deque(sorted(visits, key=lambda v: v.act_time))
    moving = deque(sorted(visits, key=lambda v: v.start))
    events, shown, now = [], [], []
    for frame in range(int((t + 3) * FPS)):
        clock = frame / FPS
        while todo and todo[0].act_time <= clock:
            todo.popleft().act(world)
        while moving and moving[0].start <= clock:
            now.append(moving.popleft())
        now = [v for v in now if v.end >= clock]
        hands = [(*v.position(clock), v.radius) for v in now]
        if world.watch and in_view(world, hands, camera.four):
            shown.append((world.watch[0], clock))
            world.watch = None
        obs = camera.look(clock, world, hands)
        if obs is not None:
            events += ledger.step(obs)
    for cheat, clock in shown:
        next(r for r in records if r["start"] <= clock < r["end"] + 0.5 and r["cheat"] == cheat)["truth"]["t_event"] = clock
    for event in events:
        record = next((r for r in records if event["t_event"] < r["end"]), records[-1])
        record["alerts" if event["type"] in ALERTS else "notes"].append(event)
    return records


def judge(record):
    """caught, wrong (another type, spot or moment) or missed, and the alerts nobody asked for."""
    alerts, truth = record["alerts"], record["truth"]
    if not truth:
        return "honest", None, alerts
    for alert in alerts:
        error = alert["t_event"] - truth["t_event"]
        if (alert["type"], alert["spot"]) == (CHEATS[truth["cheat"]], truth["spot"]) and abs(error) <= MATCH_S:
            return "caught", error, [a for a in alerts if a is not alert]
    return ("wrong" if alerts else "missed"), None, alerts


def score(records):
    table = {cheat: Counter(planted=0, caught=0, wrong_type_spot_or_time=0, missed=0) for cheat in CHEATS}
    errors, delays, false, extra, failures = [], [], [], [], []
    honest = odd = 0
    for r in records:
        verdict, error, spare = judge(r)
        where = {"table": r["table"], "round": r["round"]}
        if verdict == "honest":
            honest += 1
            odd += bool(r["odd"])
            false += [{**where, **a, "odd": r["odd"]} for a in spare]
            continue
        row = table[r["cheat"]]
        row["planted"] += 1
        row["wrong_type_spot_or_time" if verdict == "wrong" else verdict] += 1
        if verdict == "caught":
            errors.append(error)
            hit = next(a for a in r["alerts"] if a not in spare)
            delays.append(hit["t_raised"] - r["truth"]["t_event"])
            extra += [{**where, "cheat": r["cheat"], **a} for a in spare]
        else:
            failures.append({**where, "verdict": verdict, "truth": r["truth"], "alerts": r["alerts"],
                             "notes": [(n["spot"], n["detail"]["note"]) for n in r["notes"]]})
    planted = sum(row["planted"] for row in table.values())
    caught = sum(row["caught"] for row in table.values())
    size = sorted(abs(e) for e in errors)
    return {
        "honest_rounds": honest, "honest_rounds_with_odd_moves": odd, "cheat_rounds": planted,
        "caught": caught, "caught_percent": round(100 * caught / max(planted, 1), 2),
        "by_cheat": {cheat: dict(row) for cheat, row in table.items()},
        "false_alarms": len(false), "false_alarms_per_100_honest_rounds": round(100 * len(false) / max(honest, 1), 2),
        "extra_alerts_in_cheat_rounds": len(extra),
        "honest_rounds_with_a_note": sum(1 for r in records if not r["truth"] and r["notes"]),
        "t_event_error_s": size and {
            "n": len(size), "median": round(size[len(size) // 2], 3), "p95": round(size[int(0.95 * (len(size) - 1))], 3),
            "max": round(size[-1], 3), "earliest": round(min(errors), 3), "latest": round(max(errors), 3),
            "within_0.1_s": sum(e <= 0.1 + 1e-9 for e in size), "within_0.2_s": sum(e <= 0.2 + 1e-9 for e in size)},
        "alert_delay_s": delays and {"median": round(sorted(delays)[len(delays) // 2], 2), "max": round(max(delays), 2)},
        "failures": failures, "false_alarm_list": false, "extra_alert_list": extra,
    }


def check(level, scores):
    """The pass marks set in the plan before the ledger was written. None: no mark for this level."""
    caught, false = scores["caught_percent"], scores["false_alarms_per_100_honest_rounds"]
    if level == "none":
        times = scores["t_event_error_s"]
        return (caught == 100 and false == 0 and scores["extra_alerts_in_cheat_rounds"] == 0
                and times["within_0.1_s"] == times["n"])
    marks = {"low": (97, 1), "mid": (90, 3)}
    return caught >= marks[level][0] and false <= marks[level][1] if level in marks else None


def simulate(rounds, level, seed, workers=2):
    """Half the rounds are honest; the cheats take turns so each kind comes up equally often."""
    plan = [None] * (rounds - rounds // 2) + [list(CHEATS)[i % len(CHEATS)] for i in range(rounds // 2)]
    random.Random(f"{seed}/order").shuffle(plan)
    jobs = [(seed, i // ROUNDS_PER_TABLE, plan[i:i + ROUNDS_PER_TABLE], level)
            for i in range(0, rounds, ROUNDS_PER_TABLE)]
    if workers == 1:
        tables = map(play_table, jobs)
    else:
        with Pool(workers) as pool:
            tables = pool.map(play_table, jobs, chunksize=1)
    return [record for table in tables for record in table]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--noise", choices=NOISE, default="none")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    began = time.time()
    scores = score(simulate(args.rounds, args.noise, args.seed, args.workers))
    passed = check(args.noise, scores)
    report = {"data": "simulated", "simulated": True, "command": "python " + " ".join(sys.argv),
              "seed": args.seed, "rounds": args.rounds, "noise": args.noise, "passed": passed,
              "noise_settings": asdict(NOISE[args.noise]), "ledger_settings": asdict(Config()),
              "match_window_s": MATCH_S, "run_seconds": round(time.time() - began, 1), **scores}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"SIMULATED, noise {args.noise}, seed {args.seed}: caught {scores['caught']} of {scores['cheat_rounds']}"
          f" ({scores['caught_percent']} %), false alarms {scores['false_alarms_per_100_honest_rounds']} per 100"
          f" honest rounds, extra alerts {scores['extra_alerts_in_cheat_rounds']}, t_event error"
          f" {scores['t_event_error_s']}, {'no mark' if passed is None else 'PASS' if passed else 'FAIL'}")
    return passed is False


if __name__ == "__main__":
    sys.exit(main())
