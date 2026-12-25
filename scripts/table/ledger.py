"""The table ledger: turns noisy per-frame reads into cards, chips and bets that must add up.

    ledger = Ledger(Layout())
    for obs in frames:
        for event in ledger.step(obs):      # late_bet, card_swap, wrong_payout, or a not_sure note
            print(event)

Three ideas carry it:
- Reads vote. One frame proves nothing; a state counts once it is stable with hands away.
- Chips and cards only move when a hand is there (or when they were out of sight). A read that
  changes in plain view is a misread being corrected, not an event.
- An alert waits until the new state has been seen for `hold_s`. If the old state comes back
  first, there was no event.
"""
import math
from collections import Counter, deque
from dataclasses import dataclass

from rules import (DECK, card_value, chips_value, dealer_done, hand_total, is_blackjack, is_bust,
                   payout, result)

ALERTS = ("late_bet", "card_swap", "wrong_payout")
BACK = "back"
EMPTY = ()


@dataclass
class Config:
    settle_s: float = 0.4       # a new state counts after this long, stable, with hands away
    gone_s: float = 0.4         # a place must be clear and empty this long
    pay_s: float = 1.5          # a payout must be stable this long before it is judged
    hold_s: float = 1.0         # an alert needs the new state seen this long in total
    swap_s: float = 2.0         # the same for a card, which often shows only one corner
    blind_s: float = 1.5        # everything gone at once is a camera dropout, up to this long
    no_hand_s: float = 1.5      # a change with no hand near needs this long, and is a correction
    agree: float = 0.7          # share of the reads in a window that must agree
    min_conf: float = 0.5       # weaker reads are "not sure"
    swap_mm: float = 35.0       # a new face this close to a vanished one took its place
    same_mm: float = 15.0       # two faces read this close are one printed corner
    hand_margin: float = 10.0   # added to a hand's radius


def palms(hands):
    """The discs that can move things. An arm (kind "arm") only hides what is under it."""
    return [h for h in hands if h.get("kind") != "arm"]


def covers(hands, x, y, margin):
    return any(math.hypot(h["x"] - x, h["y"] - y) < h["r"] + margin for h in hands)


@dataclass
class Change:
    old: tuple
    new: tuple
    t_before: float             # last time the old state was seen
    t_event: float              # first time the new state was seen
    touched: bool               # a hand was there, or the place was out of sight
    old_seen_s: float           # how long the old state had been read


class Place:
    """One bet or payout circle: which chips are in it."""

    def __init__(self, circle, config):
        self.home = (circle.x, circle.y)
        self.x, self.y = self.home
        self.config = config
        self.chips = None               # the settled chips, sorted; None until first known
        self.reads = deque(maxlen=300)  # (t, seconds it stands for, chips or None, hand just here)
        self.last_cover = -math.inf     # last hidden, by a hand or an arm
        self.last_hand = -math.inf      # last under a hand, which can move chips
        self.previous = (None, 0, 0, 0)     # the chips before these: times, and how long seen
        self.carried_s = 0.0
        self.t_event = self.t_before = self.t_settled = -math.inf

    def seen_s(self, chips, since=-math.inf):
        """How long these chips have been read, in seconds."""
        return sum(w for t, w, value, _ in self.reads if t >= since and value == chips)

    def vote(self, t, seconds):
        """The chips most reads in the last `seconds` agree on, or None."""
        window = []
        for read in reversed(self.reads):
            if read[0] < t - seconds:
                break
            window.append(read[2])
        if len(window) < 4:
            return None
        value, count = Counter(window).most_common(1)[0]
        return value if value is not None and count >= self.config.agree * len(window) else None

    def turning_point(self, old, new):
        """Last read of `old` and first read of `new`, at the split that explains most reads."""
        reads = list(self.reads)
        # An "empty" right after a hand may be chips under a hand that was not reported.
        was_old = [chips == old and not (near and old == EMPTY) for _, _, chips, near in reads]
        best = score = sum(read[2] == new for read in reads)
        split = 0
        for i, read in enumerate(reads):
            score += was_old[i] - (read[2] == new)
            if score > best:
                best, split = score, i + 1
        t_event = next(read[0] for read in reads[split:] if read[2] == new)
        before = [read[0] for read, yes in zip(reads[:split], was_old) if yes]
        return (before[-1] if before else reads[0][0]), t_event

    def update(self, t, w, chips, xy, hands):
        """`chips` is this frame's read: a tuple, EMPTY, or None for "not sure"."""
        cfg = self.config
        if xy:
            self.x, self.y = xy
        elif self.chips == EMPTY:
            self.x, self.y = self.home
        covered = covers(hands, self.x, self.y, cfg.hand_margin)
        if covers(palms(hands), self.x, self.y, cfg.hand_margin):
            self.last_hand = t
        if covered:
            self.last_cover = t
            # "Empty" just before a hand shows up usually means the hand was reported late.
            while self.chips != EMPTY and self.reads and self.reads[-1][2] == EMPTY:
                self.reads.pop()
        if not (covered and chips == EMPTY):
            self.reads.append((t, w, chips, t - self.last_cover < 1.0))
        if t - self.last_cover < cfg.settle_s:
            return None
        new = self.vote(t, cfg.settle_s)
        if new == EMPTY:
            new = self.vote(t, cfg.gone_s)
        if new is None or new == self.chips:
            return None
        old = self.chips
        if old is None:                 # the first time this place is known
            self.chips, self.t_settled = new, t
            self.t_before = self.t_event = self.turning_point(None, new)[1]
            return None
        t_before, t_event = self.turning_point(old, new)
        hidden_s = self.seen_s(EMPTY, t_before) if EMPTY not in (old, new) else 0
        touched = self.last_hand > t_before - cfg.no_hand_s or hidden_s >= 0.25
        if not touched and self.vote(t, cfg.no_hand_s) != new:
            return None
        old_seen_s = self.seen_s(old) + self.carried_s
        self.chips, self.t_settled = new, t
        while self.reads[0][0] < t_event:       # older reads belong to older states
            self.reads.popleft()
        previous, self.previous = self.previous, (old, self.t_before, self.t_event, old_seen_s)
        self.carried_s = 0.0
        if EMPTY not in (old, new) and new == previous[0] and old_seen_s < cfg.hold_s:
            t_before, t_event, self.carried_s = previous[1:]    # a short misread: the old times hold
        if touched or EMPTY in (old, new):      # else a misread was put right: keep the times
            self.t_before, self.t_event = t_before, t_event
        return Change(old, new, t_before, t_event, touched, old_seen_s)

    def steady(self, t):
        """Seen lately, hands away, and nothing in dispute."""
        return (self.chips is not None and t - self.last_cover >= self.config.settle_s
                and self.vote(t, self.config.settle_s) == self.chips)


class Track:
    """One card face in one hand."""

    def __init__(self, face, t):
        self.face = face
        self.first = self.last = t
        self.seen_s = 0.0
        self.times = deque(maxlen=60)
        self.marks = []                 # [x, y, t, seconds] of each printed corner seen lately
        self.points = []                # the marks seen often enough to trust
        self.center = None              # card_x, card_y when the camera side gives them
        self.last_cover = -math.inf     # last hidden, by a hand or an arm
        self.last_hand = -math.inf      # last under a hand, which can move cards
        self.sure = False               # voted in as part of the hand
        self.clear_s = 0.0              # how long its place has been in view without it
        self.arm_s = 0.0                # how long only an arm has hidden it
        self.unseen = {}                # when this face came: clear_s of each card already there
        self.under_arm = {}             # and arm_s of each
        self.hidden = False             # its place was in view without it for long

    def see(self, t, w, reports):
        self.last = t
        self.clear_s = self.arm_s = 0.0
        self.hidden = False
        self.seen_s += w
        self.times.append(t)
        for r in reports:
            near = next((p for p in self.marks if math.hypot(p[0] - r["x"], p[1] - r["y"]) < 12), None)
            if near:
                near[:] = r["x"], r["y"], t, near[3] + w
            else:
                self.marks.append([r["x"], r["y"], t, w])
            if r.get("card_x") is not None:
                self.center = (r["card_x"], r["card_y"])
        self.marks = [p for p in self.marks if t - p[2] < 5.0]
        most = max(p[3] for p in self.marks)
        self.points = [p for p in self.marks if p[3] >= 0.25 * most]

    def xy(self):
        if self.center:
            return self.center
        fresh = [p for p in self.marks if self.last - p[2] < 0.3]
        return sum(p[0] for p in fresh) / len(fresh), sum(p[1] for p in fresh) / len(fresh)

    def corner_distance(self, other):
        return min(math.hypot(p[0] - q[0], p[1] - q[1]) for p in self.points for q in other.points)

    def distance(self, other):
        if self.center and other.center:
            return math.dist(self.center, other.center)
        return self.corner_distance(other)


class Hand:
    """The cards of one spot, or of the dealer."""

    def __init__(self, name, config):
        self.name = name
        self.config = config
        self.may_clear = False          # is it time for these cards to go?
        self.new_round()

    def new_round(self):
        self.tracks = {}
        self.gone = None                # once cleared: (last seen, first seen empty)
        self.final_sure = False
        self.empty_since = None
        self.taken = {}                 # the tracks of a cleared hand, in case it comes back
        self.doubt = False              # something about this hand is not sure
        self.old_faces = None           # the faces before a swap

    def faces(self, by=math.inf):
        """The hand's cards, or only those first seen by a given time."""
        tracks = self.taken if self.gone else self.tracks
        return [f for f, track in tracks.items() if track.sure and f != BACK and track.first <= by]

    def has_back(self):
        return BACK in self.tracks and self.tracks[BACK].sure

    def is_sure(self, t):
        if self.doubt:
            return False
        if self.gone:
            return self.final_sure
        newest = max((track.last for track in self.tracks.values()), default=t)
        cards = [x for x in self.tracks.values() if x.sure and x.face != BACK]
        contested = any(self.lost_to(new) for new in self.tracks.values()
                        if not new.sure and new.seen_s > 0.2 and t - new.last < 1.0)
        return not contested and not any(newest - x.last > 1.5 for x in cards)

    def hand_near(self, track, t0, t1, hand_log):
        margin = self.config.hand_margin + 20
        return any(t0 <= t <= t1 and covers(hands, p[0], p[1], margin)
                   for t, hands in hand_log for p in track.points)

    def update(self, t, w, seen, hands, hand_log):
        """`seen` maps a face to this frame's reports. Returns (kind, old track, new track) items."""
        cfg = self.config
        for face, reports in seen.items():
            if face not in self.tracks:
                self.tracks[face] = Track(face, t)
                self.tracks[face].unseen = {f: x.clear_s for f, x in self.tracks.items() if x.sure}
                self.tracks[face].under_arm = {f: x.arm_s for f, x in self.tracks.items() if x.sure}
            self.tracks[face].see(t, w, reports)
        if not self.tracks:
            return []
        for track in self.tracks.values():
            by_hand = any(covers(palms(hands), p[0], p[1], cfg.hand_margin) for p in track.points)
            if by_hand:
                track.last_hand = t
            if by_hand or any(covers(hands, p[0], p[1], cfg.hand_margin) for p in track.points):
                track.last_cover = t
                if not by_hand and track.last < t:
                    track.arm_s += w
            elif track.last < t:
                track.clear_s += w
        events = self.check_new_faces(t, hand_log)
        self.drop_misreads(t)
        events += self.check_cleared(t, hands, bool(seen), hand_log)
        return events

    def lost_to(self, new):
        """The cards of this hand that have hardly been seen since a new face showed up."""
        few = 0.15 * len(new.times)
        return [] if new.face == BACK else [
            x for x in self.tracks.values() if x.sure and x.face != BACK and not x.hidden
            and x.first < new.first and sum(seen > new.first for seen in x.times) <= few]

    def missing(self, track, t):
        return track.clear_s >= self.config.gone_s and t - track.last_cover >= self.config.gone_s

    def check_new_faces(self, t, hand_log):
        cfg = self.config
        events = []
        for new in [x for x in self.tracks.values() if not x.sure]:
            recent = [x for x in new.times if x > t - cfg.settle_s]
            if len(recent) < 4 or t - new.last_cover < cfg.settle_s or t - new.first < cfg.settle_s * 0.9:
                continue
            if new.seen_s < 0.5 * (t - new.first) and new.seen_s < cfg.hold_s:
                continue
            lost = self.lost_to(new)
            touched = self.hand_near(new, new.first - 0.6, new.first + 0.2, hand_log)
            if not lost:
                clash = any(x.sure and x.face != BACK and t - x.last < 1.0
                            and x.corner_distance(new) < cfg.same_mm for x in self.tracks.values())
                wait = cfg.no_hand_s if not touched else cfg.hold_s if clash else 0
                if new.seen_s >= wait:
                    new.sure = True
                    events.append(("card", None, new))
                continue
            old = min(lost, key=new.distance)
            if not self.missing(old, t):
                continue                # still under a hand: wait
            arm_s = new.under_arm.get(old.face, 0)      # time out of sight that an arm explains
            touched = (touched or new.first - old.last - arm_s >= 0.25
                       or arm_s > 0 and self.hand_near(old, old.last, new.first, hand_log))
            if touched and new.seen_s >= cfg.swap_s:
                events += self.replace(old, new, len(lost))
            elif not touched and new.seen_s >= max(cfg.settle_s, min(old.seen_s, 2 * cfg.no_hand_s)):
                self.doubt = self.doubt or old.seen_s >= cfg.hold_s
                del self.tracks[old.face]
                new.sure, new.first = True, min(old.first, new.first)
                if self.doubt:
                    events.append(("changed_in_view", old, new))
        return events

    def replace(self, old, new, lost):
        """A face went away under a hand and another came. Is it a swap?"""
        others = [x for x in self.tracks.values() if x.sure and x is not old]
        came = sum(1 for x in others if x.first > old.last)
        same_place = new.distance(old) <= self.config.swap_mm
        not_grown = came < lost         # no more new cards than lost ones
        new.sure = True
        if old.seen_s < self.config.hold_s:
            kind = "weak_swap"          # the old face was hardly seen: probably a misread
            del self.tracks[old.face]
        elif new.unseen.get(old.face, 0) > self.config.hold_s:
            kind = "slow_swap"          # it was out of sight for a while before the new one came
            self.doubt = True
            old.hidden = True
        elif same_place or not_grown:
            kind = "swap"
            if self.old_faces is None:
                self.old_faces = [x.face for x in others if x.face != BACK] + [old.face]
            del self.tracks[old.face]
        else:
            return []
        return [(kind, old, new)]

    def drop_misreads(self, t):
        """Forget a face that faded in plain view where a better-seen face is read."""
        for face, track in list(self.tracks.items()):
            if not self.missing(track, t):
                continue
            untouched = track.last_hand < track.last - 0.3
            if face == BACK:
                if any(x.sure and x.first > track.last - 0.3 for x in self.tracks.values() if x is not track):
                    del self.tracks[face]       # turned face up, which is legal
            elif not track.sure:
                if t - track.last > 1.0:
                    del self.tracks[face]
            elif untouched and track.seen_s < self.config.no_hand_s and any(
                    x.sure and x is not track and x.face != BACK and x.seen_s > track.seen_s
                    and t - x.last < 0.3 and x.corner_distance(track) < self.config.same_mm
                    for x in self.tracks.values()):
                del self.tracks[face]

    def check_cleared(self, t, hands, seen, hand_log):
        cfg = self.config
        cards = [x for x in self.tracks.values() if x.sure]
        if not cards:
            return []
        covered = any(covers(hands, p[0], p[1], cfg.hand_margin) for x in cards for p in x.points)
        if seen or covered:
            self.empty_since = None
            return []
        if self.empty_since is None:
            self.empty_since = t
        last = max(x.last for x in cards)
        touched = any(x.last_hand > last - 0.3 for x in cards)
        if t - self.empty_since >= (cfg.gone_s if touched and self.may_clear else cfg.no_hand_s):
            events = []
            for new in [x for x in self.tracks.values() if not x.sure and x.seen_s >= cfg.hold_s]:
                lost = self.lost_to(new)
                if lost and self.hand_near(new, new.first - 0.6, new.first + 0.2, hand_log):
                    events += self.replace(min(lost, key=new.distance), new, len(lost))
            self.final_sure = self.is_sure(t)
            self.gone = (last, self.empty_since)
            self.taken, self.tracks = self.tracks, {}
            return events
        return []

    def comes_back(self, new, t):
        """The same cards, seconds after they were cleared: they were only out of sight."""
        if not self.gone or new.face not in self.taken or t - self.gone[1] > 5:
            return False
        for face, track in self.taken.items():
            if face not in self.tracks:
                self.tracks[face] = track
                track.clear_s = 0.0
            else:
                self.tracks[face].first = track.first
                self.tracks[face].seen_s += track.seen_s
                self.tracks[face].sure = True
        self.gone = self.empty_since = None
        return True


class SpotRound:
    """What the ledger remembers about one spot during one round."""

    def __init__(self, bet):
        self.bets = {chips_value(bet)} if bet is not None else set()    # amounts a payout may match
        self.pending = None             # a bet change that waits for more evidence
        self.last_bet = bet             # the last chips seen in the bet circle
        self.doubted = None             # the bet before it changed in plain view
        self.checked = None             # the payout already judged
        self.paid = None                # the last payout seen: (chips, t_before, t_event)
        self.bet_at_clear = None        # the chips in the bet circle when the cards went
        self.done = False
        self.alerted = set()


class Ledger:
    def __init__(self, layout, config=None):
        self.layout = layout
        self.config = config or Config()
        self.t = None
        self.phase = "betting"
        self.round = 0
        self.cutoff = None              # first-seen time of the round's first card
        self.numbers = [spot.number for spot in layout.spots]
        self.places = {}
        for spot in layout.spots:
            self.places["bet", spot.number] = Place(spot.bet, self.config)
            self.places["payout", spot.number] = Place(spot.payout, self.config)
        self.hands = {n: Hand(n, self.config) for n in self.numbers}
        self.hands["dealer"] = Hand("dealer", self.config)
        self.spots = {n: SpotRound(None) for n in self.numbers}
        self.hand_log = deque(maxlen=150)
        self.alerts = []
        self.notes = []
        self.noted = set()
        self.new_events = []
        self.blind_for = 0.0

    # ---- one frame

    def step(self, obs):
        t = obs["t"]
        w = 1 / 30 if self.t is None else min(t - self.t, 0.1)
        self.t = t
        self.new_events = []
        hands = obs.get("hands", [])
        self.hand_log.append((t, palms(hands)))
        if self.is_blind(obs, w):
            return self.new_events
        self.read_stacks(t, w, obs.get("stacks", []), hands)
        self.read_cards(t, w, obs.get("cards", []), obs.get("backs", []), hands)
        if self.cutoff is not None:
            for n in self.numbers:
                self.check_bet(n, t)
                self.check_payout(n, t)
        self.update_phase()
        return self.new_events

    def is_blind(self, obs, w):
        """Cards and chips in several places cannot all go in one moment."""
        if any(obs.get(kind) for kind in ("cards", "backs", "stacks")) or palms(obs.get("hands", [])):
            self.blind_for = 0.0
            return False
        known = sum(any(x.sure for x in h.tracks.values()) for h in self.hands.values())
        known += sum(bool(place.chips) for place in self.places.values())
        self.blind_for += w
        return known > 1 and self.blind_for < self.config.blind_s

    def read_stacks(self, t, w, stacks, hands):
        found = {}
        for stack in stacks:
            zone = self.layout.zone_of(stack["x"], stack["y"], "stack", margin=9)
            if zone:
                found.setdefault(zone, []).append(stack)
        for zone, place in self.places.items():
            here = found.get(zone, [])
            unsure = any(s["chips"] is None or s.get("conf", 1) < self.config.min_conf for s in here)
            chips = None if unsure else tuple(sorted(c for s in here for c in s["chips"]))
            xy = (sum(s["x"] for s in here) / len(here), sum(s["y"] for s in here) / len(here)) if here else None
            change = place.update(t, w, chips, xy, hands)
            if change and self.cutoff is not None:
                (self.bet_changed if zone[0] == "bet" else self.payout_changed)(zone[1], change)

    def read_cards(self, t, w, cards, backs, hands):
        seen = {name: {} for name in self.hands}
        for card in list(cards) + [dict(back, face=BACK) for back in backs]:
            if card.get("conf", 1) < self.config.min_conf or card["face"] not in (*DECK, BACK):
                continue
            x, y = card["x"], card["y"]
            if card.get("card_x") is not None:
                x, y = card["card_x"], card["card_y"]
            zone = self.layout.zone_of(x, y, "card")
            if zone:
                seen[zone[1] or "dealer"].setdefault(card["face"], []).append(card)
        for name, hand in self.hands.items():
            hand.may_clear = self.phase in ("settle", "clear") or is_bust(hand.faces())
            for kind, old, new in hand.update(t, w, seen[name], hands, self.hand_log):
                if kind == "card":
                    self.card_dealt(hand, new)
                elif kind == "swap":
                    self.alert("card_swap", name, new.first, old.last,
                               {"object": "card", "old": old.face, "new": new.face})
                elif kind == "slow_swap":
                    self.note(name, f"{old.face} was out of sight before {new.face} came")
                elif kind == "changed_in_view":
                    self.note(name, f"{old.face} now reads {new.face}, and no hand was near")

    # ---- the round

    def card_dealt(self, hand, card):
        """A new card was voted in. Is it the first card of a round?"""
        if card.face not in hand.tracks:
            return                      # voted in and cleared in one frame
        if not self.all_clear() and hand.comes_back(card, self.t):
            if hand.name in self.spots:
                self.spots[hand.name].done, self.spots[hand.name].bet_at_clear = False, None
            return
        everyone = self.hands.values()
        if self.cutoff is not None:
            gone = [h.gone[0] for h in everyone if h.gone]
            over = (gone and all(h.gone or not h.faces() and not h.has_back() for h in everyone if h is not hand)
                    and all(x.first > max(gone) for x in hand.tracks.values() if x.sure))
            if not over:
                if hand.gone:           # cards in a cleared hand: it was not clear after all
                    hand.final_sure = False
                return
            for n in self.numbers:
                self.close_spot(n)
        # Live tracks of any kind count: the first frames of a card may be misread.
        self.cutoff = min(x.first for h in everyone for x in h.tracks.values() if self.t - x.last < 1.0)
        for h in everyone:
            if h.gone:
                live = h.tracks
                h.new_round()
                h.tracks = live
        self.round += 1
        self.phase = "play"
        self.noted = set()
        self.spots = {n: SpotRound(self.places["bet", n].chips) for n in self.numbers}

    def all_clear(self):
        """Every hand of this round has been taken away."""
        hands = self.hands.values()
        return any(h.gone for h in hands) and all(h.gone or not h.faces() and not h.has_back() for h in hands)

    def update_phase(self):
        if self.cutoff is None:
            return
        if self.all_clear():
            waiting = any(not self.spots[n].done and self.hands[n].gone for n in self.numbers)
            paid = any(self.places["payout", n].chips for n in self.numbers)
            self.phase = "clear" if waiting or paid else "betting"
            return
        players = [self.hands[n].faces() for n in self.numbers if self.hands[n].faces()]
        dealer = self.hands["dealer"]
        if dealer.gone or any(self.hands[n].gone for n in self.numbers) and self.phase == "settle":
            self.phase = "clear"
        elif self.phase == "play" and players and (
                (dealer_done(dealer.faces()) and not dealer.has_back())
                or all(len(p) >= 2 and (is_bust(p) or is_blackjack(p)) for p in players)):
            self.phase = "settle"

    def outcome(self, n, by=math.inf):
        """The result of a spot, or None while it is open. `by`: judged on the cards seen by then."""
        dealer = self.hands["dealer"]
        cards, house = self.hands[n].faces(by), dealer.faces(by)
        if len(cards) < 2:
            return None
        if is_bust(cards):
            return "lose"
        if is_blackjack(cards) and len(house) == 1 and card_value(house[0]) < 10:
            return "blackjack"
        if len(house) >= 2 and not dealer.has_back() and (is_blackjack(cards) or dealer_done(house)):
            return result(cards, house)
        return None

    def sure_of(self, n):
        if not self.hands[n].is_sure(self.t):
            return False
        return is_bust(self.hands[n].faces()) or self.hands["dealer"].is_sure(self.t)

    def fair_payouts(self, n, outcome):
        """Every gain that would be right. After a swap or a late bet the old state counts too:
        that incident has its own alert."""
        results = {outcome}
        hand, house = self.hands[n], self.hands["dealer"]
        for cards, dealer in ((hand.old_faces, house.faces()), (hand.faces(), house.old_faces)):
            if cards and dealer:
                results.add(result(cards, dealer))
        gains = {gain for r in results for bet in self.spots[n].bets for gain in payout(bet, r)}
        return {max(gain, 0) for gain in gains}

    # ---- bets

    def bet_changed(self, n, change):
        spot = self.spots[n]
        value = chips_value(change.new)
        last_bet, spot.last_bet = spot.last_bet, change.new or spot.last_bet
        if change.old == EMPTY and change.new == last_bet:
            spot.pending = None                 # the same bet again: it was only out of sight
            return
        pending = spot.pending
        if not change.touched:
            if pending:
                pending.new = change.new
                if change.new == pending.old:
                    spot.pending = None
            else:
                self.note(n, "the bet reads differently, and no hand was near")
                spot.doubted = change.old if spot.doubted is None else spot.doubted
                spot.bets.add(value)
            return
        if pending:
            spot.pending = None
            if change.old_seen_s < self.config.hold_s:
                spot.bets.discard(chips_value(pending.new))
            if change.new == pending.old:
                return
            if change.old_seen_s >= 0.6 * self.config.hold_s:
                self.judge_bet(n, pending)
            else:                               # too short to count: one change, not two
                if change.old_seen_s > 0.3:
                    self.note(n, "the bet may have changed, but too briefly to tell")
                change.old, change.t_before = pending.old, pending.t_before
                change.old_seen_s = pending.old_seen_s
        if spot.doubted is not None:
            change.old, spot.doubted = spot.doubted, None
            if change.new == change.old:
                return
        spot.pending = change
        if change.new:
            spot.bets.add(value)

    def check_bet(self, n, t):
        spot, bet = self.spots[n], self.places["bet", n]
        pending = spot.pending
        if pending and bet.chips == pending.new and bet.seen_s(pending.new, pending.t_event) >= self.config.hold_s:
            spot.pending = None
            self.judge_bet(n, pending)

    def judge_bet(self, n, change):
        spot, hand = self.spots[n], self.hands[n]
        old, new = chips_value(change.old), chips_value(change.new)
        if change.t_before < self.cutoff:       # it may have been in time
            if change.t_before < self.cutoff < change.t_event - 0.5:
                self.note(n, "a hand hid the bet while the first card came")
            spot.bets = {new}
            return
        if old == new or hand.gone and change.t_event >= hand.gone[0]:
            return
        if self.all_clear() and change.t_event >= max(h.gone[0] for h in self.hands.values() if h.gone):
            return                              # a bet for the next round
        if not change.new:
            if self.outcome(n, by=change.t_event):
                return                          # collected, or taken back after the result
            if not hand.is_sure(self.t):
                self.note(n, "the bet went away, but the cards are not sure")
                return
        if change.old_seen_s < 0.6 * self.config.hold_s:
            self.note(n, "the bet may have changed after the first card")
            return
        spot.bets.add(new)
        self.alert("late_bet", n, change.t_event, change.t_before,
                   {"object": "bet", "old": list(change.old), "new": list(change.new),
                    "old_value": old, "new_value": new})

    # ---- payouts

    def payout_changed(self, n, change):
        spot = self.spots[n]
        place = self.places["payout", n]
        if change.new:
            spot.paid = (change.new, place.t_before, place.t_event)
        elif spot.paid and change.old_seen_s < self.config.hold_s:
            spot.paid = None                    # too short to trust
            self.note(n, "a payout came and went too fast to read")
            spot.checked = "unread"

    def check_payout(self, n, t):
        spot, hand = self.spots[n], self.hands[n]
        if spot.done or not hand.faces():
            return
        place, bet = self.places["payout", n], self.places["bet", n]
        decided = self.outcome(n)
        stable = place.steady(t) and t - max(place.t_settled, place.last_cover) >= self.config.pay_s \
            and place.vote(t, self.config.pay_s) == place.chips
        taken = place.chips == EMPTY and place.seen_s(EMPTY) >= self.config.hold_s
        if spot.paid and decided and spot.checked != spot.paid[0] and (stable or taken):
            self.judge_payout(n, decided)
        if hand.gone and spot.bet_at_clear is None:
            spot.bet_at_clear = bet.chips
        if hand.gone and t - hand.gone[1] >= self.config.hold_s:
            settled = place.steady(t) and bet.steady(t)
            if settled or t - hand.gone[1] > 4:
                self.close_spot(n)

    def judge_payout(self, n, outcome):
        spot = self.spots[n]
        chips, t_before, t_event = spot.paid
        if not self.sure_of(n) and not spot.done:
            return                              # look again later
        spot.checked = chips
        if not self.sure_of(n) or not spot.bets:
            self.note(n, "a payout could not be checked: the cards or the bet are not sure")
            return
        value, fair = chips_value(chips), self.fair_payouts(n, outcome)
        if value not in fair:
            problem = "overpaid" if value > max(fair) else "underpaid"
            self.payout_alert(n, problem, outcome, value, fair, t_before, t_event)

    def close_spot(self, n):
        """The cards are gone: a win must have been paid and a lost bet collected."""
        spot, hand = self.spots[n], self.hands[n]
        if spot.done or not hand.gone:
            return
        spot.done = True
        place, bet = self.places["payout", n], self.places["bet", n]
        outcome = self.outcome(n)
        if not outcome or not self.sure_of(n) or not spot.bets:
            self.note(n, "the result could not be checked: the cards or the bet are not sure")
            return
        if spot.paid and spot.checked != spot.paid[0]:
            self.judge_payout(n, outcome)
        t_before, t_event = hand.gone
        fair = self.fair_payouts(n, outcome)
        if outcome in ("win", "blackjack") and not spot.paid and 0 not in fair:
            if spot.checked == "unread" or not place.steady(self.t):
                self.note(n, "no payout was seen, but the place was not clear")
            else:
                self.payout_alert(n, "not paid", outcome, 0, fair, t_before, t_event)
        elif outcome == "lose" and spot.bet_at_clear:
            # A stack that reads "not sure" is still a stack.
            if sum(w for t, w, chips, _ in bet.reads if t >= t_event and chips != EMPTY) >= 0.4:
                self.payout_alert(n, "lost bet not collected", outcome, 0, fair, t_before, t_event)

    def payout_alert(self, n, problem, outcome, value, fair, t_before, t_event):
        self.alert("wrong_payout", n, t_event, t_before,
                   {"object": "payout" if value or outcome != "lose" else "bet", "problem": problem,
                    "result": outcome, "paid": value, "expected": sorted(fair)})

    # ---- output

    def alert(self, kind, spot, t_event, t_before, detail):
        """One alert of a kind per spot and round; a repeat is the same incident."""
        done = self.spots[spot].alerted if spot in self.spots else self.noted
        if kind in done:
            return
        done.add(kind)
        event = {"type": kind, "spot": spot, "t_event": t_event, "t_before": t_before,
                 "t_raised": self.t, "detail": detail}
        self.alerts.append(event)
        self.new_events.append(event)

    def note(self, spot, text):
        if (spot, text) in self.noted:
            return
        self.noted.add((spot, text))
        event = {"type": "not_sure", "spot": spot, "t_event": self.t, "t_before": self.t,
                 "t_raised": self.t, "detail": {"note": text}}
        self.notes.append(event)
        self.new_events.append(event)

    @property
    def state(self):
        """The table as plain data. `cards` and `stacks` have the fields web/twin.js draws."""
        cards, stacks, spots = [], [], []
        for name, hand in self.hands.items():
            for face, track in hand.tracks.items():
                if track.sure:
                    x, y = track.xy()
                    cards.append({"face": face, "x": round(x, 1), "y": round(y, 1), "spot": name,
                                  "unsure": self.t - track.last > 1.5 and self.t - track.last_cover > 1.5})
        for (kind, n), place in self.places.items():
            if place.chips:
                stacks.append({"kind": kind, "spot": n, "x": round(place.x, 1), "y": round(place.y, 1),
                               "chips": list(place.chips), "value": chips_value(place.chips)})
        for n in self.numbers:
            bet = self.places["bet", n].chips
            spots.append({"number": n, **self.hand_state(n), "bet": None if bet is None else chips_value(bet),
                          "result": self.outcome(n) if self.cutoff is not None else None,
                          "alerts": sorted(self.spots[n].alerted)})
        return {"t": self.t, "phase": self.phase, "round": self.round, "cutoff": self.cutoff,
                "spots": spots, "dealer": self.hand_state("dealer"), "cards": cards, "stacks": stacks,
                "alerts": self.alerts[-20:], "notes": self.notes[-20:]}

    def hand_state(self, name):
        hand = self.hands[name]
        faces = [] if hand.gone else hand.faces()
        total, soft = hand_total(faces)
        return {"faces": faces, "total": total, "soft": soft, "sure": hand.is_sure(self.t or 0)}
