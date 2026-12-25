"""The README's still figures, drawn from results/ and the pictures they were measured on.

    python scripts/media/figures.py angle                   images/stack-angle.png
    python scripts/media/figures.py middle --work DIR       images/blank-middle.png
    python scripts/media/figures.py photos --work DIR       images/real-photos.png
    python scripts/media/figures.py limit --work DIR        images/fifty-boxes.png

DIR holds what the repo doesn't: diagnosis decks, the photo set, the detector's checkpoint and the board's logs.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio")) + "/brand"]
import charts as C  # noqa: E402
import fine as F  # noqa: E402
import tokens as T  # noqa: E402
import typo  # noqa: E402

GAP = 36


def results(name):
    return json.loads((ROOT / "results" / name).read_text())


def rgb(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def sheet(size, title, sub):
    im = T.ground(size, "low", seed=7).convert("RGB")
    d = ImageDraw.Draw(im)
    typo.put(d, (GAP, 92), title, "ExtraBold", 52, T.TEXT)
    typo.put(d, (GAP, 146), sub, "SemiBold", 30, T.TEXT_2)
    return im, d


def done(im, name):
    T.paste_mark(im, im.width - GAP, im.height - 24)
    im.save(ROOT / "images" / name)
    print("images/" + name)


def angle(_):
    """The stack reader against the side camera's height, 2,000 unseen stacks at each angle."""
    rep = results("gates/gate3_stacks_generated.json")
    deg = [5, 10, 15, 20, 30, 40, 60]
    right = [100 * rep[f"st_test_elev{d}"]["all"]["right"] for d in deg]
    wrong = [100 * rep[f"st_test_elev{d}"]["all"]["wrong"] for d in deg]

    def plot(fig, ax):
        ax.set_xlim(2, 63)
        ax.set_ylim(0, 124)
        C.bands(ax, [10, 30], ["ok", "ok"], {"ok": ("ok", "Works here")})
        ax.plot(deg, right, color=C.hexc(T.ACCENT), lw=C.px(5), marker="o", ms=C.px(16))
        ax.plot(deg, wrong, color=C.hexc(T.TEXT), lw=C.px(4), marker="o", ms=C.px(12))
        ax.text(41.5, right[5] + 5, "Read right", color=C.hexc(T.ACCENT), fontsize=C.px(30), fontweight="bold")
        ax.text(41.5, wrong[5] + 24, "Read wrong", color=C.hexc(T.TEXT), fontsize=C.px(30), fontweight="bold", ha="left")
        ax.set_xticks(deg, [f"{d}°" for d in deg])
        ax.set_yticks([0, 50, 100], ["0 %", "50 %", "100 %"])
    C.chart(ROOT / "images/stack-angle.png", "Keep the side camera low", "Stacks of up to 5 chips, by the camera's angle above the table",
            ["Generated stacks, chip designs kept out of training"], plot, seed=7)
    print("images/stack-angle.png", dict(zip(deg, zip(right, wrong))))


def middle(a):
    """The shortcut the first detector took: whole cards against blank ones."""
    rep = results("gates2/blank_middle.json")

    def card(path, i):
        z = np.load(path)
        img, alpha = z["faces"][i].astype(float), z["alpha"][..., None] / 255.0
        img = Image.fromarray(cv2.cvtColor((img * alpha + np.array([0x25, 0x28, 0x17]) * (1 - alpha)).astype(np.uint8), cv2.COLOR_BGR2RGB))
        return img.resize((252, 352), Image.LANCZOS)
    im, d = sheet((1600, 900), "It had learned the picture, not the corner", "Same tables, same corners. Only the middle of the cards is gone")
    for n, (folder, words, key) in enumerate((("dkH", "Whole cards", "whole_cards"), ("dkB0", "Corners only", "blank_middle"))):
        x = 110 + n * 760
        for k, i in enumerate((4, 23)):                 # the 5 of spades and the jack of hearts
            im.paste(card(a.work / "diag" / folder / "test_501.npz", i), (x + k * 280, 196))
        typo.put(d, (x, 606), words, "Bold", 36, T.TEXT)
        first, second = 100 * rep["first_detector"][key], 100 * rep["second_detector"][key]["right"]
        for y, name, value, hot in ((680, "First detector", first, n == 1), (744, "After new training", second, False)):
            typo.put(d, (x, y), name, "SemiBold", 32, T.TEXT_2)
            typo.put(d, (x + 350, y), f"{value:.1f} %" if value < 100 else "100 %", "ExtraBold", 46, T.ACCENT if hot else T.TEXT)
    typo.put(d, (GAP, 846), "Corners read right, 449 on 24 generated tables", "SemiBold", 26, T.TEXT_2)
    done(im, "blank-middle.png")


PHOTOS = (1, 2, 11, 13)
CUT = {13: 95}           # rows cut off the top: that photo has part of a face there


def photos(a):
    """Real cards, other people's photos: right in blue, wrong in red, cards it missed in the caption."""
    import torch
    from eval_detector import decode
    from eval_real_cards import TRUE_NAMES
    from tablegen.decks import CARDS
    from train_detector import build
    files = sorted((a.photos / "test/images").glob("*.jpg"))
    files = files[::max(1, len(files) // 16)][:16]
    model = build(a.work / "vendor/YOLOX")
    model.load_state_dict(torch.load(a.work / "runs/second/s/last.pth", map_location="cpu", weights_only=False)["model"])
    model.eval()
    rep = results("gates2/real_853.json")
    im, d = sheet((1600, 1330), f"Real cards: {100 * rep['found']:.1f} % found, {rep['wrong_reads']} wrong names",
                  f"{rep['cards']} cards in {rep['photos']} photos taken by someone else")
    size = ((1600 - 3 * GAP) // 2, 540)
    for n, pick in enumerate(PHOTOS):
        f = files[pick]
        rows = [q.split() for q in (a.photos / "test/labels" / (f.stem + ".txt")).read_text().splitlines()]
        truth = {TRUE_NAMES[int(q[0])] for q in rows if q} - {None}
        img = cv2.resize(cv2.imread(str(f)), (853, 640), interpolation=cv2.INTER_LINEAR)
        pad = np.full((640, 864, 3), 114, np.uint8)
        pad[:, :853] = img
        with torch.no_grad():
            boxes, _, classes = decode(model(torch.from_numpy(pad.transpose(2, 0, 1)).float()[None])[0].numpy(), 0.4)
        top = CUT.get(pick, 0)
        k = max(size[0] / 853, size[1] / (640 - top))
        left = (853 * k - size[0]) / 2
        pic = rgb(img).resize((round(853 * k), round(640 * k)), Image.LANCZOS).crop((round(left), round(top * k), round(left) + size[0], round(top * k) + size[1]))
        o, read = F.Overlay(pic), set()
        for (x0, y0, x1, y1), c in zip(boxes, classes):
            if c < 52:
                name = CARDS[c]
                read.add(name)
                o.box((x0 * k - left, (y0 - top) * k, (x1 - x0) * k, (y1 - y0) * k), F.AZURE if name in truth else F.ALERT)
        pic = o.render().convert("RGB")
        x, y = GAP + n % 2 * (size[0] + GAP), 180 + n // 2 * (size[1] + 24)
        im.paste(pic, (x, y))
        missed, wrong = sorted(truth - read), sorted(read - truth)
        words = "All found" if not missed else f"Missed: {', '.join(missed)}"
        if wrong:
            words += f"  Wrong: {', '.join(wrong)}"
        wide = typo.width(words, "Bold", 30) + 32
        d.rectangle((x, y + size[1] - 52, x + wide, y + size[1]), fill=T.INK)
        typo.put(d, (x + 16, y + size[1] - 16), words, "Bold", 30, T.TEXT)
        print(f.name, words)
    typo.put(d, (GAP, 1308), "Photos: LibreYOLO/poker-cards-cxcvz, CC BY 4.0", "SemiBold", 24, T.TEXT_2)
    done(im, "real-photos.png")


def limit(a):
    """The fullest table on the board: IMSDK's own post-processing against the whole output."""
    n = 52                                              # a table with four corners a card
    cap = cv2.VideoCapture(str(a.work / "full_table.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    img = cap.read()[1]
    size = (1600 - 3 * GAP) // 2
    h = round(size * 9 / 16)
    im, d = sheet((1600, 200 + h + 150), "A full table needs more than 50 boxes", "The same frame on the IQ-9075, with the same network")
    for i, (most, name) in enumerate(((50, "qtimlpostprocess"), (150, "Our reader"))):
        line = (a.work / f"limit/limit_full_table_{most}_1.jsonl").read_text().splitlines()[n]
        boxes = json.loads(line)["boxes"]
        pic = rgb(img).resize((size, h), Image.LANCZOS)
        q = ImageDraw.Draw(pic)
        for _, _, x, y, w, high in boxes:
            q.rectangle((x * size - 2, y * h - 2, (x + w) * size + 2, (y + high) * h + 2), outline=F.AZURE, width=3)
        x = GAP + i * (size + GAP)
        im.paste(pic, (x, 180))
        typo.put(d, (x, 180 + h + 62), f"{len(boxes)} of 110 boxes", "ExtraBold", 46, T.TEXT if i else T.ACCENT)
        typo.put(d, (x, 180 + h + 108), name, "SemiBold", 30, T.TEXT_2)
        print(most, len(boxes))
    done(im, "fifty-boxes.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("figure", choices=["angle", "middle", "photos", "limit"])
    ap.add_argument("--work", type=Path)
    ap.add_argument("--photos", type=Path, help="the photo set of eval_real_cards.py")
    a = ap.parse_args()
    {"angle": angle, "middle": middle, "photos": photos, "limit": limit}[a.figure](a)


if __name__ == "__main__":
    main()
