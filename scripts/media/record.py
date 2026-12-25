"""Record the app as a clean video: the same page, frame by frame, on a clock of its own.

    python scripts/media/record.py --replay DIR --hands found --models runs --shape 4x3 --from 2.4 --ask 4.3 --out hero_4x3.mp4

The engine sees every frame of the clip in order, from its start. Recording begins at --from; at --ask the
picture stands still and asks "Did you see it?"; then the app goes on by itself: alert, rewind, hold. Nothing on
screen is drawn by hand. --stills DIR also keeps the frames at --at, as PNG. Needs playwright and Google Chrome.
"""
import argparse
import base64
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/app"), str(ROOT / "scripts/table"), str(ROOT / "scripts"),
                os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio")) + "/brand"]
import server  # noqa: E402
from observe import OracleModels, TorchModels  # noqa: E402

SIZES = {"16x9": (1920, 1080), "4x3": (1440, 1080), "4x5": (1080, 1350), "9x16": (1080, 1920)}
FPS = 30


def data(jpeg):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def screens(engine, start, ask, ask_s, question, tail):
    """(jpeg, state, close-ups) at 30 a second. The clock stands still while the question is asked."""
    source, now, fed = engine.source.frames(), 0.0, -1.0
    asked, done, frame = ask is None, False, None
    while True:
        while not done and fed < now + 1e-6:
            frame = next(source, None)
            if frame is None:
                done = True
                break
            fed = frame.t
            engine.process(frame, now)
        jpeg, state = engine.screen(now)
        clip = engine.director.clip
        close = [data(j) for _, j in clip.close] if clip and clip.close else None
        if now >= start:
            if not asked and now >= ask:
                asked = True
                for _ in range(round(ask_s * FPS)):
                    yield jpeg, {**state, "question": question}, close
            yield jpeg, state, close
        if done and state["mode"] == "live":
            tail -= 1 / FPS
            if tail <= 0:
                return
        if done and state["mode"] == "hold" and now - engine.director.since > 2.6:
            return                                          # end on the moment, not on the empty live picture
        now += 1 / FPS


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", required=True)
    brain = ap.add_mutually_exclusive_group(required=True)
    brain.add_argument("--oracle", action="store_true")
    brain.add_argument("--models")
    brain.add_argument("--boxes", help="the boxes the board saved for this clip (decode_video.py), with --stacks stack.onnx")
    ap.add_argument("--stacks", help="with --oracle: read the chips with this stack reader (last.pth), not from the script; with --boxes: the reader as ONNX")
    ap.add_argument("--yolox", default=str(ROOT / "vendor/YOLOX"))
    ap.add_argument("--hands", choices=["truth", "found"], default="truth")
    ap.add_argument("--shape", choices=SIZES, nargs="+", default=["16x9"])
    ap.add_argument("--from", dest="start", type=float, default=0.0)
    ap.add_argument("--ask", type=float)
    ap.add_argument("--ask-s", type=float, default=1.3)
    ap.add_argument("--question", default="Did you see it?")
    ap.add_argument("--tail", type=float, default=0.5)
    ap.add_argument("--out", required=True, help="with {shape} in it for several shapes")
    ap.add_argument("--at", type=float, nargs="*", default=[], help="video seconds to keep as stills beside the video")
    a = ap.parse_args()
    if a.boxes:
        from imsdk_source import BoardModels
        models, a.hands = BoardModels(a.stacks), "found"
    else:
        models = OracleModels() if a.oracle else TorchModels(a.models, a.yolox)
    if a.stacks and not a.boxes:
        models = with_stack_reader(models, a.stacks)
    engine = server.Engine(server.Replay(a.replay, boxes=a.boxes), models, fast=True, loop=False, quality=95, find_hands=a.hands == "found")
    film = list(screens(engine, a.start, a.ask, a.ask_s, a.question, a.tail))
    for e in engine.alerts:
        print(f"alert: {e['type']} at spot {e['spot']}, {e['t_event']:.2f} s, raised {e['t_raised']:.2f} s")
    web = server.serve(engine, 0)
    jobs = [threading.Thread(target=shoot, args=(film, shape, a.out.format(shape=shape), web.server_address[1], a.at)) for shape in a.shape]
    for job in jobs:                                        # two at a time: each runs a browser and an encoder
        while sum(j.is_alive() for j in jobs if j.ident) >= 2:
            next(j for j in jobs if j.ident and j.is_alive()).join(0.5)
        job.start()
    for job in jobs:
        job.join()


def with_stack_reader(models, path):
    import torch
    from stack_net import StackNet, decide
    saved = torch.load(path, map_location="cpu", weights_only=False)
    models.torch, models.decide, models.level, models.device = torch, decide, saved["level"], "cpu"
    models.reader = StackNet().eval()
    models.reader.load_state_dict(saved["model"])
    models.read_stacks = TorchModels.read_stacks.__get__(models)
    models.label = "Preview: card faces from the script"
    return models


def shoot(film, shape, out, port, at):
    import tokens as T
    from PIL import Image
    from playwright.sync_api import sync_playwright
    w, h = SIZES[shape]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pipe = subprocess.Popen([os.environ.get("FFMPEG") or shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-vf",
                             "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", out],
                            stdin=subprocess.PIPE)
    lift = 0.24 if shape == "9x16" else 0.0
    shade, last, frame = T.BugShade(lift=lift), None, None
    with sync_playwright() as p:
        page = p.chromium.launch(channel="chrome").new_page(viewport={"width": w, "height": h})
        page.goto(f"http://127.0.0.1:{port}/?shape={shape}&still")
        for i, (jpeg, state, close) in enumerate(film):
            key = (id(jpeg), str(state))
            if key != last:
                last = key
                page.evaluate("([s, c, k]) => window.still(s, c, k)", [state, data(jpeg), close])
                from io import BytesIO
                frame = Image.open(BytesIO(page.screenshot(type="jpeg", quality=96))).convert("RGB")
                frame = T.paste_bug(frame, colour=shade(frame), lift=lift)
            pipe.stdin.write(np.asarray(frame).tobytes())
            if any(round(t * FPS) == i for t in at):
                frame.save(f"{Path(out).with_suffix('')}_{i / FPS:04.1f}.png")
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit(f"ffmpeg failed for {out}")
    print(f"{out}: {len(film) / FPS:.1f} s, {Path(out).stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
