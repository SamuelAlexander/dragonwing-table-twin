"""Blackjack rules for the table ledger: hand totals, results and correct payouts.

Section numbers point to the Massachusetts Gaming Commission blackjack rules (file dated 2026-04-09).
Version 1 leaves out splits, double downs and insurance.
"""

CHIP_VALUES = {"red": 5, "green": 25, "black": 100}
SMALLEST_CHIP = min(CHIP_VALUES.values())
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
SUITS = ("S", "H", "D", "C")
DECK = tuple(rank + suit for suit in SUITS for rank in RANKS)


def rank_of(card):
    """The rank of a card name: "10H" gives "10"."""
    return card[:-1]


def card_value(card):
    """2 to 10 at face value, court cards 10, an ace 11 until hand_total says otherwise (2(b))."""
    rank = rank_of(card)
    if rank == "A":
        return 11
    return 10 if rank in ("J", "Q", "K") else int(rank)


def hand_total(cards):
    """(total, soft). Soft means one ace still counts as 11."""
    total = sum(card_value(card) for card in cards)
    aces_as_11 = sum(rank_of(card) == "A" for card in cards)
    while total > 21 and aces_as_11:
        total -= 10                     # this ace counts as 1 instead
        aces_as_11 -= 1
    return total, aces_as_11 > 0


def is_blackjack(cards):
    """An ace and a ten-value card, as the first two cards."""
    return len(cards) == 2 and hand_total(cards)[0] == 21


def is_bust(cards):
    return hand_total(cards)[0] > 21


def dealer_done(cards):
    """The dealer stands on every 17, soft ones too (12(b), option 1)."""
    return len(cards) >= 2 and hand_total(cards)[0] >= 17


def result(player, dealer):
    """"blackjack", "win", "push" or "lose", from the player's side (3(a), 3(b))."""
    if is_bust(player):
        return "lose"                   # a busted hand loses even if the dealer busts later
    if is_blackjack(player):
        return "push" if is_blackjack(dealer) else "blackjack"
    if is_blackjack(dealer):
        return "lose"                   # a dealer blackjack beats a 21 made of more cards
    player_total, dealer_total = hand_total(player)[0], hand_total(dealer)[0]
    if dealer_total > 21 or player_total > dealer_total:
        return "win"
    return "push" if player_total == dealer_total else "lose"


def payout(bet, outcome):
    """What the player should gain, as a tuple of accepted amounts (negative: the bet is lost).

    Blackjack pays 3 to 2 and a win 1 to 1 (3(e)). A red chip is the smallest, so 3 to 2 on some
    bets cannot be paid exactly. Then the multiple of 5 on either side is accepted.
    """
    if outcome == "lose":
        return (-bet,)
    if outcome == "push":
        return (0,)
    if outcome == "win":
        return (bet,)
    if outcome != "blackjack":
        raise ValueError(f"unknown result: {outcome}")
    if bet * 3 % (2 * SMALLEST_CHIP) == 0:
        return (bet * 3 // 2,)
    lower = bet * 3 // (2 * SMALLEST_CHIP) * SMALLEST_CHIP
    return (lower, lower + SMALLEST_CHIP)


def chips_value(chips):
    """The value of a list of chip colors."""
    return sum(CHIP_VALUES[color] for color in chips)
