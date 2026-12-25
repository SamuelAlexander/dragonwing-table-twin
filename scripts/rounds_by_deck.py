"""Split the scored rounds by deck, as listed in rounds_decks.json before any result. The marks belong to all rounds.

    python scripts/rounds_by_deck.py --dump DIR      # DIR: what score_rounds.py saved with --dump
"""
import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path("results/gates2")
KINDS = ("right", "wrong", "not_sure", "missed")


def part(rows, dump):
    cheats, honest = [r for r in rows if r["cheat"]], [r for r in rows if not r["cheat"]]
    caught = [r for r in cheats if r["verdict"] == "caught"]
    out = {"rounds": len(rows), "cheats": len(cheats), "caught": len(caught),
           "rewind_within_0.2_s": sum(abs(r["rewind_error_s"]) <= 0.2 for r in caught),
           "honest": len(honest), "honest_with_false_alert": sum(bool(r["alerts"]) for r in honest),
           "false_alerts": sum(len(r["alerts"]) for r in honest),
           "not_caught": [r["clip"] for r in cheats if r["verdict"] != "caught"],
           "rewind_over_0.2_s": {r["clip"]: r["rewind_error_s"] for r in caught if abs(r["rewind_error_s"]) > 0.2}}
    for kind in ("corners", "stacks"):
        c = Counter()
        for r in rows:
            c.update(json.loads(gzip.decompress((dump / f"{r['clip']}.json.gz").read_bytes()))["reads"][kind])
        n = sum(c[k] for k in KINDS)
        out[kind] = {"n": n, **{k: c[k] for k in (*KINDS, "extra")}, "right_percent": round(100 * c["right"] / n, 2)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dump", type=Path, required=True)
    a = ap.parse_args()
    clips = json.loads((HERE / "rounds_hands_found.json").read_text())["clips"]
    decks = json.loads((HERE / "rounds_decks.json").read_text())
    other = set(decks["other_suit_color_rounds"])
    if {c["clip"] for c in clips} != set(decks["rounds"]):
        raise SystemExit("the scored rounds are not the listed ones")
    report = {"what": "All rounds first, they carry the marks; then by deck. Listed before any result.", "data": "rendered",
              "command": "python " + " ".join(sys.argv),
              "all_60": part(clips, a.dump),
              "red_and_black_decks_48": part([c for c in clips if c["clip"] not in other], a.dump),
              "other_suit_colors_12": part([c for c in clips if c["clip"] in other], a.dump)}
    (HERE / "rounds_by_deck.json").write_text(json.dumps(report, indent=1) + "\n")
    for name in ("all_60", "red_and_black_decks_48", "other_suit_colors_12"):
        print(name, report[name])


if __name__ == "__main__":
    main()
