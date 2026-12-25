"""The blackjack rules and the table layout."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "table"))
from layout import Layout  # noqa: E402
from rules import (DECK, chips_value, dealer_done, hand_total, is_blackjack, is_bust, payout,  # noqa: E402
                   result)


@pytest.mark.parametrize("cards, total", [
    (["10H", "7C"], (17, False)), (["AS", "6D"], (17, True)), (["AS", "6D", "KH"], (17, False)),
    (["AS", "AH"], (12, True)), (["AS", "AH", "AD", "8C"], (21, True)), (["AS", "KH"], (21, True)),
    (["KS", "QH", "2D"], (22, False)), (["AS", "AH", "KD", "9C"], (21, False)), ([], (0, False))])
def test_totals(cards, total):
    assert hand_total(cards) == total


def test_deck():
    assert len(set(DECK)) == 52


def test_blackjack_is_two_cards():
    assert is_blackjack(["AS", "10H"]) and not is_blackjack(["7S", "7H", "7D"])
    assert not is_blackjack(["AS"]) and not is_blackjack(["AS", "5H", "5D"])
    assert is_bust(["KS", "QH", "2D"]) and not is_bust(["KS", "QH", "AD"])


def test_dealer_stands_on_all_17s():
    assert dealer_done(["AS", "6D"]) and dealer_done(["10S", "7D"]) and dealer_done(["KS", "6D", "KH"])
    assert not dealer_done(["10S", "6D"]) and not dealer_done(["KS"])


@pytest.mark.parametrize("player, dealer, expected", [
    (["10S", "9S"], ["10H", "8H"], "win"), (["10S", "8S"], ["10H", "8H"], "push"),
    (["10S", "7S"], ["10H", "8H"], "lose"), (["10S", "7S"], ["10H", "6H", "9H"], "win"),
    (["10S", "7S", "9S"], ["10H", "6H", "9H"], "lose"),         # both bust: the player lost first
    (["AS", "KS"], ["7H", "7D", "7C"], "blackjack"), (["AS", "KS"], ["AH", "KH"], "push"),
    (["7S", "7H", "7D"], ["AH", "KH"], "lose")])
def test_results(player, dealer, expected):
    assert result(player, dealer) == expected


@pytest.mark.parametrize("bet, outcome, gains", [
    (25, "win", (25,)), (25, "lose", (-25,)), (25, "push", (0,)), (100, "blackjack", (150,)),
    (10, "blackjack", (15,)), (5, "blackjack", (5, 10)), (15, "blackjack", (20, 25)),
    (25, "blackjack", (35, 40))])
def test_payouts(bet, outcome, gains):
    assert payout(bet, outcome) == gains


def test_payout_refuses_unknown_results():
    with pytest.raises(ValueError):
        payout(5, "won")


def test_chip_values():
    assert chips_value(["red", "green", "black", "red"]) == 135


def test_zones():
    layout = Layout()
    for spot in layout.spots:
        assert layout.zone_of(spot.bet.x, spot.bet.y, "stack") == ("bet", spot.number)
        assert layout.zone_of(spot.payout.x, spot.payout.y, "stack") == ("payout", spot.number)
        assert spot.payout.x > spot.bet.x and spot.bet.r == 40
        middle = ((spot.cards.x0 + spot.cards.x1) / 2, (spot.cards.y0 + spot.cards.y1) / 2)
        assert layout.zone_of(*middle, "card") == ("cards", spot.number)
        assert spot.cards.y0 > spot.bet.y + spot.bet.r and layout.dealer.y0 > spot.cards.y1
    assert layout.zone_of(0, 180, "card") == ("dealer", None)
    assert layout.zone_of(0, 0, "stack") is None and layout.zone_of(440, 240, "card") is None
    with pytest.raises(ValueError):
        layout.zone_of(0, 0, "hand")


def test_stack_margin():
    layout, bet = Layout(), Layout().spots[0].bet
    assert layout.zone_of(bet.x + 45, bet.y, "stack") is None
    assert layout.zone_of(bet.x + 45, bet.y, "stack", margin=9) == ("bet", 1)


def test_everything_is_on_the_table_and_apart():
    layout = Layout()
    zones = [layout.dealer] + [s.cards for s in layout.spots]
    for i, a in enumerate(zones):
        assert -layout.width / 2 <= a.x0 < a.x1 <= layout.width / 2
        assert -layout.height / 2 <= a.y0 < a.y1 <= layout.height / 2
        assert not any(a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1 for b in zones[i + 1:])
    circles = [c for s in layout.spots for c in (s.bet, s.payout)]
    for i, a in enumerate(circles):
        assert abs(a.x) + a.r <= layout.width / 2 and abs(a.y) + a.r <= layout.height / 2
        assert all((a.x - b.x) ** 2 + (a.y - b.y) ** 2 >= (a.r + b.r) ** 2 for b in circles[i + 1:])


def test_layout_survives_json():
    layout = Layout()
    assert Layout.from_dict(json.loads(json.dumps(layout.to_dict()))) == layout
