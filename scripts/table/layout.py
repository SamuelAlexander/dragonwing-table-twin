"""Where things belong on the table, in millimeters.

The table is seen from above: x to the right, y up the image (away from the players), and (0, 0)
at the table center. Spots are numbered 1 to 3 from left to right as the camera sees them.
"""
from dataclasses import asdict, dataclass, field


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, x, y):
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


@dataclass
class Circle:
    x: float
    y: float
    r: float = 40.0

    def contains(self, x, y, margin=0.0):
        return (x - self.x) ** 2 + (y - self.y) ** 2 <= (self.r + margin) ** 2


@dataclass
class Spot:
    number: int
    bet: Circle
    payout: Circle
    cards: Rect


def default_spots():
    """Three equal spots. The bet and payout circles leave 20 mm of felt between them."""
    return [Spot(number=i + 1,
                 bet=Circle(center - 50, -195),
                 payout=Circle(center + 50, -195),
                 cards=Rect(center - 145, -145, center + 145, 105))
            for i, center in enumerate((-300, 0, 300))]


@dataclass
class Layout:
    width: float = 900.0
    height: float = 500.0
    dealer: Rect = field(default_factory=lambda: Rect(-320, 115, 320, 245))
    spots: list = field(default_factory=default_spots)

    def spot(self, number):
        return next(spot for spot in self.spots if spot.number == number)

    def zone_of(self, x, y, kind, margin=0.0):
        """The zone a point lies in, or None. A margin (under 10 mm) widens the stack circles.

        kind "card" gives ("dealer", None) or ("cards", spot number).
        kind "stack" gives ("bet", spot number) or ("payout", spot number).
        """
        if kind == "card":
            if self.dealer.contains(x, y):
                return ("dealer", None)
            return next((("cards", s.number) for s in self.spots if s.cards.contains(x, y)), None)
        if kind == "stack":
            for spot in self.spots:
                if spot.bet.contains(x, y, margin):
                    return ("bet", spot.number)
                if spot.payout.contains(x, y, margin):
                    return ("payout", spot.number)
            return None
        raise ValueError(f'kind is "card" or "stack", not {kind!r}')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        spots = [Spot(s["number"], Circle(**s["bet"]), Circle(**s["payout"]), Rect(**s["cards"]))
                 for s in data["spots"]]
        return cls(data["width"], data["height"], Rect(**data["dealer"]), spots)
