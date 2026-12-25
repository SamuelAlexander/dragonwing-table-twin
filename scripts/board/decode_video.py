"""Run the table detector over a video file inside the QIM SDK container and log every box.

    source -> hardware decode -> qtimlvconverter -> qtimltflite (NPU) -> qtimlpostprocess -> this script

    python3 scripts/board/decode_video.py --input clip.mp4 --model table_s_w8a8.tflite \
        --labels models/table_labels.json --out results/board/clip.jsonl
Each output line is one frame: {"n": 0, "pts": ns, "boxes": [[label, score, x, y, w, h], ...]},
with coordinates from 0 to 1 of the frame.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from imsdk_source import MAX_BOXES, Detector, clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--confidence", type=float, default=30.0, help="percent, the lowest score kept")
    ap.add_argument("--results", type=int, default=MAX_BOXES, help="most boxes a frame (IMSDK's own default is 5)")
    ap.add_argument("--core", type=int, default=0)
    a = ap.parse_args()
    Gst.init(None)
    detector = Detector(a.model, a.labels, core=a.core, conf=a.confidence / 100, results=a.results)
    # The video branch ends in the encoder, not a bare fakesink: without a real consumer the decoder
    # hands out buffers the converter can't use.
    p = Gst.parse_launch(
        f"{clip(a.input)} ! queue ! tee name=t "
        "t. ! queue ! v4l2h264enc capture-io-mode=4 output-io-mode=5 ! fakesink sync=false async=false "
        f"t. ! queue ! {detector.chain} ! queue ! appsink name=det emit-signals=true sync=false async=false max-buffers=0")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out = open(a.out, "w")
    n, t_first, t_last = 0, None, None

    def on_sample(sink):
        nonlocal n, t_first, t_last
        try:
            buf = sink.emit("pull-sample").get_buffer()
            boxes = [[label, round(score, 2), *(round(v, 5) for v in place)]
                     for label, score, *place in detector.boxes(buf.extract_dup(0, buf.get_size()))]
            out.write(json.dumps({"n": n, "pts": buf.pts, "boxes": boxes}) + "\n")
            t_last = time.time()
            t_first = t_first or t_last
            n += 1
        except Exception:                          # an exception here would stop the pipeline silently
            traceback.print_exc()
        return Gst.FlowReturn.OK

    p.get_by_name("det").connect("new-sample", on_sample)
    p.set_state(Gst.State.PLAYING)
    msg = p.get_bus().timed_pop_filtered(300 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
    if msg is None or msg.type == Gst.MessageType.ERROR:
        print("FAILED", msg.parse_error() if msg else "timeout after 300 s", file=sys.stderr)
    p.set_state(Gst.State.NULL)
    out.close()
    fps = (n - 1) / (t_last - t_first) if n > 1 else 0
    print(json.dumps({"frames": n, "fps_after_first": round(fps, 2), "out": a.out}))
    sys.exit(0 if n and msg and msg.type == Gst.MessageType.EOS else 1)


if __name__ == "__main__":
    main()
