"""What the screen shows: the drawn table as plain data for web/twin.js, and an alert in words.

The ledger decides what is on the table. This file only adds what a drawing needs: where a card's
center is, how it lies, in which order the chips are stacked, and what a spot should be paid.
"""
import copy
import math
from collections import Counter

from ledger import BACK, covers
from rules import CHIP_VALUES, chips_value, hand_total, payout

CARD_W, CARD_H = 63, 88
CORNER = (25, 32)                   # a printed corner index, from the card's center (decks differ by 3 mm)
RANK_WORDS = {"J": "jack", "Q": "queen", "K": "king", "A": "ace"}
SUIT_WORDS = {"S": "spades", "H": "hearts", "D": "diamonds", "C": "clubs"}
COUNT_WORDS = ("no", "a", "two", "three", "four", "five")
NOTE_S = 5.0                        # a "not sure" note stays on screen this long


# ---- where a card lies

class Poses:
    """Card centers and angles from the printed corners. Two opposite corners settle it; after
    that one corner is enough to follow the card."""

    def __init__(self):
        self.known = {}             # (hand, face) -> [x, y, angle in radians]

    def corners(self, pose):
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        return [(x + i * CORNER[0] * c - j * CORNER[1] * s, y + i * CORNER[0] * s + j * CORNER[1] * c)
                for i, j in ((-1, 1), (1, -1), (1, 1), (-1, -1))]

    def update(self, name, face, points):
        old = self.known.get((name, face))
        new = self.from_pair(points)
        if new and old:
            near = math.dist(new[:2], old[:2]) < 10
            new = [o + 0.2 * (n - o) for o, n in zip(old, new)] if near else new
        if not new:
            x, y = points[0]
            if old:                 # follow the nearest corner, but not its jitter
                u, v = min(self.corners(old), key=lambda c: math.dist(c, (x, y)))
                far = math.dist((u, v), (x, y)) > 8
                new = [old[0] + x - u, old[1] + y - v, old[2]] if far else old
            else:                   # in a fanned hand the corner that shows is the top left one
                new = [x + CORNER[0], y - CORNER[1], 0.0]
        self.known[name, face] = new

    @staticmethod
    def from_pair(points):
        pairs = [(p, q) for i, p in enumerate(points) for q in points[i + 1:]
                 if abs(math.dist(p, q) - 2 * math.hypot(*CORNER)) < 12]
        found = []
        for p, q in pairs:
            top, foot = (p, q) if p[1] > q[1] else (q, p)
            angle = math.atan2(top[1] - foot[1], top[0] - foot[0])
            for side in (-1, 1):    # the pair may be either diagonal: take the straighter card
                a = angle - math.atan2(CORNER[1], side * CORNER[0])
                a = (a + math.pi / 2) % math.pi - math.pi / 2
                found.append([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, a])
        best = min(found, key=lambda f: abs(f[2]), default=None)
        if best and abs(best[2]) < math.radians(2):     # decks print the index a little differently
            best[2] = 0.0
        return best


# ---- the drawn table

def spot_name(spot):
    return "Dealer cards" if spot == "dealer" else f"Spot {spot}"


def money(values):
    return " or ".join(str(v) for v in values)


class Painter:
    """Turns the ledger's state and this frame's reads into one picture."""

    def __init__(self, ledger):
        self.ledger, self.layout = ledger, ledger.layout
        self.poses = Poses()
        self.order = {}             # (kind, spot) -> chips bottom to top, as last read
        self.incidents = {}         # spot -> alerts of the running round, by type
        self.round = 0

    def picture(self, obs, events):
        """Call once per frame, right after Ledger.step."""
        ledger, state = self.ledger, self.ledger.state
        t = state["t"]
        if ledger.round != self.round:
            self.round, self.incidents = ledger.round, {}
        for event in events:
            if event["type"] != "not_sure":
                self.incidents.setdefault(event["spot"], {})[event["type"]] = event
        self.follow_cards(obs)
        self.follow_stacks(obs)
        live = state["phase"] != "betting"
        cards = [self.card(c) for c in state["cards"]]
        cards.sort(key=lambda c: (str(c["spot"]), c["x"]))
        stacks = [self.stack(s, t) for s in state["stacks"]]
        picture = {"t": round(t, 3), "phase": state["phase"], "cards": cards, "stacks": stacks,
                   "spots": [self.spot(s, t, live) for s in state["spots"]],
                   "dealer": {"y": 180, "total": None, "unsure": False}}
        faces = state["dealer"]["faces"]
        if faces:
            picture["dealer"].update(total=str(state["dealer"]["total"]), unsure=not state["dealer"]["sure"])
        for spot, incidents in self.incidents.items():
            for event in incidents.values():
                if live or t - event["t_raised"] < 3:
                    mark(picture, event)
        place_totals(picture)
        picture["note"] = self.note(picture, t)
        return picture

    def follow_cards(self, obs):
        points = {}
        for card in obs.get("cards", []):
            zone = self.layout.zone_of(card["x"], card["y"], "card")
            if zone:
                points.setdefault((zone[1] or "dealer", card["face"]), []).append((card["x"], card["y"]))
        for (name, face), found in points.items():
            self.poses.update(name, face, found)
        live = {(name, face) for name, hand in self.ledger.hands.items() for face in hand.tracks}
        self.poses.known = {k: v for k, v in self.poses.known.items() if k in live or k in points}

    def follow_stacks(self, obs):
        for stack in obs.get("stacks", []):
            zone = self.layout.zone_of(stack["x"], stack["y"], "stack", margin=9)
            if zone and stack["chips"] and tuple(sorted(stack["chips"])) == self.ledger.places[zone].chips:
                self.order[zone] = list(stack["chips"])

    def card(self, c):
        x, y, a = c["x"], c["y"], 0.0
        if c["face"] != BACK:
            x, y, a = self.poses.known.get((c["spot"], c["face"]), (x, y, a))
        return {"face": c["face"], "x": round(x, 1), "y": round(y, 1), "rot": round(-math.degrees(a), 1),
                "spot": c["spot"], "unsure": c["unsure"]}

    def stack(self, s, t):
        zone = s["kind"], s["spot"]
        chips = self.order.get(zone)
        if not chips or sorted(chips) != sorted(s["chips"]):
            chips = sorted(s["chips"], key=lambda c: -CHIP_VALUES[c])
        return {**s, "chips": list(chips), "unsure": self.unread(zone, t)}

    def unread(self, zone, t):
        """The last reads all said "not sure", with no hand in the way."""
        place = self.ledger.places[zone]
        reads = [r for r in list(place.reads)[-20:] if t - r[0] < 0.6]
        covered = covers(self.ledger.hand_log[-1][1], place.x, place.y, 10)
        return len(reads) >= 5 and not covered and all(r[2] is None for r in reads)

    def spot(self, s, t, live):
        n = s["number"]
        at, rounds = self.layout.spot(n), self.ledger.spots[n]
        incidents = self.incidents.get(n, {})
        out = {"number": n, "x": at.bet.x, "y": at.bet.y, "px": at.payout.x, "py": at.payout.y,
               "cards_x": (at.cards.x0 + at.cards.x1) / 2, "bet": s["bet"] or None, "bet_unsure": self.unread(("bet", n), t),
               "total": str(s["total"]) if s["faces"] else None, "unsure": bool(s["faces"]) and not s["sure"],
               "result": None, "pays": None, "alert": None}          # pays: the right amounts
        if live and s["result"] and not rounds.done and s["sure"]:
            out["result"] = "Bust" if s["total"] > 21 else s["result"].replace("lose", "lost").capitalize()
            # A swapped card leaves the right payout open; a late chip does not count for it.
            if s["bet"] and not any("card_swap" in self.incidents.get(k, {}) for k in (n, "dealer")):
                late = incidents.get("late_bet")
                bet = late["detail"]["old_value"] if late else s["bet"]
                out["pays"] = sorted({max(g, 0) for g in payout(bet, s["result"])})
        return out

    def note(self, picture, t):
        """One calm line about what can't be read, or None."""
        spots = [str(s["number"]) for s in picture["spots"] if s["bet_unsure"]]
        if spots:
            return f"Not sure: the chips on spot{'s' * (len(spots) > 1)} {' and '.join(spots)} can't be read"
        for c in picture["cards"]:
            if c["unsure"]:
                return "Not sure: " + ("a dealer card" if c["spot"] == "dealer" else f"a card on spot {c['spot']}") \
                    + " can't be read"
        for note in reversed(self.ledger.notes):
            if t - note["t_raised"] < NOTE_S:
                return f"Not sure, {spot_name(note['spot']).lower()}: {note['detail']['note']}"
        return None

    # -- the object of an alert

    def with_place(self, event):
        """The event, plus where its object lies, when each card was first seen, and which chips were paid."""
        event = {**event, "place": self.object_place(event), "first_seen": {
            (name, face): track.first for name, hand in self.ledger.hands.items() for face, track in hand.tracks.items()}}
        if event["detail"].get("paid"):
            event["paid_chips"] = self.ledger.spots[event["spot"]].paid[0]
        return event

    def object_place(self, event):
        """{kind, x, y, w, h} in mm; w and h are the size of its mark."""
        n, detail = event["spot"], event["detail"]
        if event["type"] == "card_swap":
            x, y, a = self.poses.known.get((n, detail["new"]), (*self.ledger.hands[n].tracks[detail["new"]].xy(), 0))
            c, s = abs(math.cos(a)), abs(math.sin(a))
            return {"kind": "card", "x": x, "y": y, "w": CARD_W * c + CARD_H * s + 10, "h": CARD_W * s + CARD_H * c + 10}
        kind = detail["object"]
        place = self.ledger.places[kind, n]
        size = 49 if (detail.get("paid") or detail.get("new") or detail.get("problem") == "lost bet not collected") else 88
        return {"kind": kind, "x": place.x, "y": place.y, "w": size, "h": size}


def before_after(event):
    """The words under the two close-ups of the object."""
    detail = event["detail"]
    if event["type"] == "card_swap":
        return card_words(detail["old"]), card_words(detail["new"])
    if event["type"] == "late_bet":
        return tuple(f"{len(c)} chip{'' if len(c) == 1 else 's'}" for c in (detail["old"], detail["new"]))
    if detail["problem"] in ("overpaid", "underpaid"):
        return "Nothing paid yet", f"Paid {detail['paid']}"
    return ("Before", "After") if detail["problem"] == "not paid" else ("With the cards", "Still there")


def place_totals(picture):
    """A hand's total stands right of its last card."""
    for name, target in hands_of(picture):
        cards = [c for c in picture["cards"] if c["spot"] == name]
        if cards:
            target["cards_right"] = round(max(c["x"] for c in cards) + 43, 1)
            target["cards_y"] = round(sum(c["y"] for c in cards) / len(cards), 1)


def mark(picture, event):
    """Puts an alert's red mark on its object in one picture."""
    n, detail = event["spot"], event["detail"]
    if event["type"] == "card_swap":
        for c in picture["cards"]:
            if c["spot"] == n and c["face"] == detail["new"]:
                c["alert"] = True
        return
    spot = next(s for s in picture["spots"] if s["number"] == n)
    spot["alert"] = detail["object"]
    if event["type"] == "late_bet":
        stack = find_stack(picture, "bet", n)
        if stack:
            stack["late"] = late_chips(stack["chips"], detail)


def late_chips(chips, detail):
    """Positions of the chips that were not there before, counted from the bottom."""
    extra = Counter(detail["new"]) - Counter(detail["old"])
    found = []
    for i in range(len(chips) - 1, -1, -1):
        if extra[chips[i]] > 0:
            extra[chips[i]] -= 1
            found.append(i)
    return sorted(found)


def hindsight(shots, event, final):
    """The pictures of a rewind. Live, the ledger needs a moment before it believes a change; now
    that it is known, the change goes where it happened: at t_event."""
    n, detail = event["spot"], event["detail"]
    place = event["place"]
    out = []
    for shot in shots:
        p = copy.deepcopy(shot.picture)
        p["note"] = None
        after = shot.t >= event["t_event"] - 1e-6
        spot = next((s for s in p["spots"] if s["number"] == n), p["dealer"])
        add_cards(p, shot.t, final, event["first_seen"])
        clear_marks(p, n)
        if event["type"] == "late_bet":
            chips = detail["new"] if after else detail["old"]
            put_stack(p, "bet", n, place, in_order(chips, final if after else shot.picture, "bet", n))
            spot["bet"], spot["bet_unsure"] = chips_value(chips) or None, False
        elif detail.get("paid") and after:
            put_stack(p, "payout", n, place, in_order(event["paid_chips"], final, "payout", n))
        elif event["type"] == "card_swap" and after:
            p["cards"] = [c for c in p["cards"] if (c["spot"], c["face"]) != (n, detail["old"])]
            spot["unsure"] = False
        if after:
            mark(p, event)
            if event["type"] == "wrong_payout":
                spot["result"] = None                   # the sentence says it, and the label needs the room
        for name, target in hands_of(p):
            faces = [c["face"] for c in p["cards"] if c["spot"] == name and c["face"] != BACK]
            target["total"] = str(hand_total(faces)[0]) if faces else None
        place_totals(p)
        out.append(p)
    return out


def add_cards(picture, t, final, first_seen):
    """Cards the ledger had not settled yet at t, though the camera had already seen them."""
    known = {(c["spot"], c["face"]) for c in picture["cards"]}
    for c in final["cards"]:
        key = c["spot"], c["face"]
        if key not in known and first_seen.get(key, math.inf) <= t + 1e-6:
            picture["cards"] = [k for k in picture["cards"] if not (                        # it was turned over
                k["face"] == BACK and k["spot"] == c["spot"] and math.dist((k["x"], k["y"]), (c["x"], c["y"])) < 20)]
            picture["cards"].append({**c, "unsure": False})
    picture["cards"].sort(key=lambda c: (str(c["spot"]), c["x"]))


def hands_of(picture):
    return [(s["number"], s) for s in picture["spots"]] + [("dealer", picture["dealer"])]


def find_stack(picture, kind, n):
    return next((s for s in picture["stacks"] if (s["kind"], s["spot"]) == (kind, n)), None)


def in_order(chips, picture, kind, n):
    """These chips, bottom to top as that picture has them, or the highest value first."""
    seen = find_stack(picture, kind, n)
    if seen and sorted(seen["chips"]) == sorted(chips):
        return list(seen["chips"])
    return sorted(chips, key=lambda c: -CHIP_VALUES[c])


def put_stack(picture, kind, n, place, chips):
    picture["stacks"] = [s for s in picture["stacks"] if (s["kind"], s["spot"]) != (kind, n)]
    if chips:
        picture["stacks"].append({"kind": kind, "spot": n, "x": round(place["x"], 1), "y": round(place["y"], 1),
                                  "chips": chips, "value": chips_value(chips), "unsure": False})


def clear_marks(picture, n):
    for s in picture["spots"]:
        if s["number"] == n:
            s["alert"] = None
    for item in picture["cards"] + picture["stacks"]:
        if item["spot"] == n:
            item.pop("alert", None)
            item.pop("late", None)


# ---- an alert in words

def card_words(face):
    return f"{RANK_WORDS.get(face[:-1], face[:-1])} of {SUIT_WORDS[face[-1]]}"


def chip_words(chips):
    """["red", "red"] gives "two red chips"; the ending goes by the last color: "two red and a green chip"."""
    count = Counter(chips)
    parts = [f"{COUNT_WORDS[k]} {c}" for c, k in count.items()]
    return " and ".join(parts) + (" chip" if list(count.values())[-1:] == [1] else " chips")


def describe(event, cutoff):
    """The words for one alert: they name a spot and an object, never a person."""
    kind, detail, spot = event["type"], event["detail"], spot_name(event["spot"])
    if kind == "late_bet":
        after = event["t_event"] - cutoff
        old, new = Counter(detail["old"]), Counter(detail["new"])
        came, went = list((new - old).elements()), list((old - new).elements())
        when = f"{after:.1f} s after the first card"
        if came and went:
            title = f"{detail['old_value']} became {detail['new_value']}"
            say, tick = f"the bet changed from {detail['old_value']} to {detail['new_value']}", "Bet changes"
        else:
            moved, sign = came or went, "+" if came else "\u2212"
            colors = " ".join(dict.fromkeys(moved)) if len(set(moved)) == 1 else ""
            title = f"{sign}{len(moved)} {colors + ' ' if colors else ''}chip{'s' if len(moved) > 1 else ''}"
            say = f"{chip_words(moved)} {'arrived' if came else 'left'}"
            tick = f"Chip{'s' if len(moved) > 1 else ''} {'arrive' if came else 'leave'}{'' if len(moved) > 1 else 's'}"
        short = title if came and went else f"{title.split(' ')[0]} chip{'s' if len(came or went) > 1 else ''}"
        return {"title": title, "sentence": f"{spot}: {say} {when}", "chip": f"Late bet, {spot.lower()}",
                "live": f"Late bet  {short}  {after:.1f} s", "tick": tick}
    if kind == "card_swap":
        old, new = card_words(detail["old"]), card_words(detail["new"])
        ranks = [w.split(" ")[0] for w in (old, new)]
        same = ranks[0] == ranks[1]
        title = "Another suit" if same else f"{ranks[0]} became {ranks[1]}".capitalize()
        return {"title": title, "sentence": f"{spot}: the {old} became the {new}",
                "chip": f"Swapped card, {spot.lower()}", "live": f"Swapped card  {title.lower()}", "tick": "Card changes"}
    paid, owed, problem = detail["paid"], money(detail["expected"]), detail["problem"]
    words = {"chip": f"Wrong payout, {spot.lower()}", "tick": "Paid"}
    if problem == "lost bet not collected":
        return {**words, "title": "Lost bet still there", "sentence": f"{spot}: the hand lost, but the bet was not collected",
                "live": "Wrong payout  lost bet still there", "tick": "Cards cleared"}
    result = {"win": "a win", "push": "a push", "blackjack": "a blackjack", "lose": "a lost hand"}[detail["result"]]
    if problem == "not paid":
        return {**words, "title": f"Paid 0, not {owed}", "sentence": f"{spot}: {result} should pay {owed}, but nothing came",
                "live": f"Wrong payout  0, not {owed}", "tick": "Cards cleared"}
    return {**words, "title": f"Paid {paid}, not {owed}", "sentence": f"{spot}: {result} should pay {owed}, but {paid} came",
            "live": f"Wrong payout  {paid}, not {owed}"}
