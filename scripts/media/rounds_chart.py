"""Every rendered round of the second attempt as a dot, split by deck: images/rounds.png.

    ~/qai-hub-env/bin/python scripts/media/rounds_chart.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.expanduser("~/Projects/studio/brand"))
import charts as C  # noqa: E402
import tokens as T  # noqa: E402

ROWS = [("late_chip_added", "Chip added late"), ("late_chip_removed", "Chip taken back late"), ("card_swap", "Card swapped"),
        ("overpay", "Paid too much"), ("underpay", "Paid too little"), ("loss_not_collected", "Lost bet left"), ("honest", "Honest rounds")]
rep = json.load(open("results/gates2/rounds_hands_found.json"))
other = set(json.load(open("results/gates2/rounds_decks.json"))["other_suit_color_rounds"])
split = json.load(open("results/gates2/rounds_by_deck.json"))
good, bad = split["red_and_black_decks_48"], split["other_suit_colors_12"]


def plot(fig, axes):
    alert, warn, text = (C.hexc(c) for c in (T.ALERT, T.WARN, T.TEXT))
    for ax, names, title in ((axes[0, 0], [c for c in rep["clips"] if c["clip"] not in other], "Red and black decks, 48 rounds"),
                             (axes[0, 1], [c for c in rep["clips"] if c["clip"] in other], "Other suit colors, 12 rounds")):
        wide = 10 if ax is axes[0, 0] else 5
        span = 10 if ax is axes[0, 0] else 7
        ax.set_xlim(-0.7, span - 0.3)
        ax.set_ylim(8.75, -1.25)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(-0.45, -0.95, title, color=text, fontsize=C.px(27), fontweight="bold", va="center")
        for r, (key, label) in enumerate(ROWS):
            row = sorted((c for c in names if c["clip"].startswith(key)), key=lambda c: abs(c["rewind_error_s"] or 0) > 0.2)
            if ax is axes[0, 0]:
                ax.text(-0.75, r, label, color=text, fontsize=C.px(25), ha="right", va="center")
            for i, c in enumerate(row):
                x, y = i % wide, r + i // wide * 0.8
                late = c["rewind_error_s"] is not None and abs(c["rewind_error_s"]) > 0.2
                miss = c["verdict"] in ("missed", "wrong", "false_alert")
                ax.scatter([x], [y], s=430, color="none" if miss or late else text, edgecolors=alert if miss else warn if late else "none", linewidths=4)
                if miss or late:
                    ax.text(x + 0.42, y, "Missed" if miss else "Rewind 0.6 s early" if abs(c["rewind_error_s"]) < 0.65 else "Rewind 0.7 s early",
                            color=text, fontsize=C.px(22), fontweight="bold", va="center")


a = split["all_60"]
C.chart("images/rounds.png", f"{a['caught']} of {a['cheats']} cheats caught, {a['false_alerts']} false alerts",
        f"60 rendered rounds, a dot each. Filled: right. Red and black decks: {good['caught']} of {good['cheats']}. "
        f"Other suit colors: {bad['caught']} of {bad['cheats']}.",
        "Rendered rounds, never used for training. Never tried on a real table.", plot, left=290, bottom=10, right=10,
        grid={"ncols": 2, "width_ratios": [10, 7]}, seed=7)
