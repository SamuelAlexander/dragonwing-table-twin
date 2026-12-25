"""Corners read right, suit by suit, from the confusion counts of the final test: writes results/gates2/by_suit.json.

    python scripts/by_suit.py
"""
import json
from pathlib import Path

GATES = Path(__file__).resolve().parents[1] / "results/gates2"


def shares(names, counts):
    """`counts` has a row per true corner and a column per answer; the last column is `missed`."""
    out = {}
    for suit, letter in (("hearts", "H"), ("spades", "S"), ("clubs", "C"), ("diamonds", "D")):
        rows = [i for i, n in enumerate(names[:52]) if n.endswith(letter)]
        n = sum(sum(counts[i]) for i in rows)
        out[suit] = {"corners": n, "right_percent": round(100 * sum(counts[i][i] for i in rows) / n, 1),
                     "missed_percent": round(100 * sum(counts[i][-1] for i in rows) / n, 1)}
    return out


def main():
    final, inks = (json.loads((GATES / f).read_text()) for f in ("final_by_card.json", "suit_colors_test.json"))
    result = {"published_deck": shares(final["names"], final["counts"]["final_published_2.13"]),
              "same_tables_other_ink": {k: shares(inks["names"] + ["missed"] * (inks["names"][-1] != "missed"), v)
                                        for k, v in inks["counts"].items()}}
    (GATES / "by_suit.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
