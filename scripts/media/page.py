"""One look for every clip: a sentence on top, the picture below it, and a tiny label that says what kind of picture it is."""
import os
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter

sys.path.append(os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio")) + "/brand")
import tokens as T  # noqa: E402
import typo  # noqa: E402

FPS = 30
# size, height of the band with the sentence, top of the sentence in it, largest letters, left margin, right margin
SHAPES = {"16x9": ((1920, 1080), 190, 0, 84, 70, 70), "4x3": ((1440, 1080), 210, 0, 78, 56, 56),
          "4x5": ((1080, 1350), 270, 0, 76, 48, 48), "9x16": ((1080, 1920), 560, 220, 84, 60, 140)}


class Page:
    def __init__(self, shape, note, deep=False):
        """deep: a 9:16 picture runs down to the edge of the screen, behind the phone's buttons, and the band above it is lower."""
        self.size, self.band, self.top, self.big, self.left, self.right = SHAPES[shape]
        self.note, self.deep, self.tall = note, deep and shape == "9x16", shape == "9x16"
        self.foot = self.size[1] - (440 if self.tall else 0)        # a phone's buttons cover what is below
        if self.deep:
            self.band = 470
        self.shot = (self.size[0], (self.size[1] if self.deep else self.foot) - self.band)
        self.clear_foot = self.foot - self.band                     # in the picture: words stay above this
        self.ground = Image.new("RGB", self.size, T.INK)
        self.bug = T.BugShade(lift=0.24 if self.tall else 0.0)
        self.label = self.tiny(note)

    def tiny(self, note):
        """What kind of picture it is, in the bottom left corner: 1.5 % of the short side, white at 60 %, a soft shadow, no box.
        Returns what Image.paste takes: the words, their place and their mask."""
        size = round(0.015 * min(self.size))
        w, h = round(typo.width(note, "SemiBold", size)) + 20, size + 20
        mask = Image.new("L", (w, h))
        typo.put(ImageDraw.Draw(mask), (10, 10 + size * 0.8), note, "SemiBold", size, 255)
        shadow = mask.filter(ImageFilter.GaussianBlur(3)).point(lambda v: min(round(v * 1.2), 150))
        words = mask.point(lambda v: round(v * 0.6))
        alpha = Image.composite(Image.new("L", (w, h), 255), shadow, words)
        color = Image.composite(Image.new("RGB", (w, h), (255, 255, 255)), Image.new("RGB", (w, h)), words)
        return color, (self.left - 10, self.foot - h - 8), alpha

    def page(self, picture, words):
        img = self.ground.copy()
        img.paste(picture, (0, self.band))
        d = ImageDraw.Draw(img)
        if words.startswith("Alert"):
            d.rectangle((0, self.top, self.size[0], self.band - 1), fill=T.ALERT_FILL)
        room = self.band - self.top
        size, lines = self.big, []
        while True:                                     # the largest letters that fit in two lines
            try:
                lines = typo.balance(words, "ExtraBold", size, self.size[0] - self.left - self.right, 2)
                if len(lines) * size * 1.12 < room - 36:
                    break
            except typo.LineTooLong:
                pass
            size -= 2
        y = self.top + (room - len(lines) * size * 1.12) / 2 + size * 0.86
        for line in lines:
            typo.put(d, (self.left, y), line, "ExtraBold", size, T.TEXT)
            y += size * 1.12
        img.paste(*self.label)
        return self.bug_on(img)

    def plate(self, img, words, size, x, y, middle=False):
        """Words on ink, kept inside the picture."""
        w = typo.width(words, "ExtraBold", size) + size * 0.8
        x = min(max(x - (w / 2 if middle else 0), 8), img.width - w - 8)
        d = ImageDraw.Draw(img)
        d.rectangle((x, y, x + w, y + size * 1.45), fill=T.INK)
        typo.put(d, (x + size * 0.4, y + size * 1.07), words, "ExtraBold", size, T.TEXT)

    def camera(self, img, name):
        self.plate(img, name, 26, self.left - 10, 20)
        return img

    def bug_on(self, img):
        out = T.paste_bug(img, colour=self.bug(img), lift=0.24 if self.tall else 0.0)
        return out if out is not None else img

    def film(self, beats, out):
        """Writes the video. A beat is (name, seconds, picture at x from 0 to 1, words or words at x)."""
        pipe = subprocess.Popen([os.environ.get("FFMPEG") or shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo",
                                 "-pix_fmt", "rgb24", "-s", "{}x{}".format(*self.size), "-r", str(FPS), "-i", "-", "-vf",
                                 "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "fast",
                                 "-crf", "17", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                                 "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        for _, seconds, picture, words in beats:
            n = round(seconds * FPS)
            for x in (i / max(n - 1, 1) for i in range(n)):
                pipe.stdin.write(self.page(picture(x), words(x) if callable(words) else words).tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise SystemExit(f"ffmpeg could not write {out}")
