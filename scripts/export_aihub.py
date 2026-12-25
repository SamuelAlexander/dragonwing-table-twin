"""Compile the table detector to a w8a8 TFLite for the IQ-9075 with Qualcomm AI Hub.

Inputs and outputs match the YOLOX in Qualcomm's IMSDK samples, so `qtimlpostprocess module=yolov8`
can decode it:
    image      uint8 [1, H, W, 3]  RGB
    boxes      float [1, N, 4]  x1 y1 x2 y2 in input pixels, cut 2 px inside the picture's edge
    scores     float [1, N]     objectness x best class probability
    class_idx  float [1, N]
The network is w8a8; only the box arithmetic after it runs in float (see exact_boxes).
The box decoding wrapper is adapted from the YOLOX model in Qualcomm AI Hub Models, Copyright (c)
2025 Qualcomm Technologies, Inc. and/or its subsidiaries, BSD-3-Clause.

    python scripts/export_aihub.py --ckpt last.pth --size 1088 1920 --calib DIR --out models/table_s --check
    ... --submit   (runs the AI Hub jobs)
"""
import argparse
import copy
import json
import random
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_detector import NC, build  # noqa: E402


class PlainSiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


def replace_silu(m):
    for n, c in m.named_children():
        if isinstance(c, nn.SiLU):
            setattr(m, n, PlainSiLU())
        else:
            replace_silu(c)
    return m


def bgr_to_rgb_stem(m):
    """Training used BGR; permute the first convolution once so the graph takes the camera's RGB.
    The Focus stem stacks four copies of the three channels, so each triple is reversed."""
    conv = m.backbone.backbone.stem.conv.conv
    conv.weight.data = conv.weight.data[:, [g * 3 + 2 - c for g in range(4) for c in range(3)]].clone()


class Exportable(nn.Module):
    def __init__(self, model, h, w):
        super().__init__()
        self.model = replace_silu(model)
        g, s = [], []
        for st in model.head.strides:
            yv, xv = torch.meshgrid(torch.arange(h // st), torch.arange(w // st), indexing="ij")
            g.append(torch.stack((xv, yv), 2).view(1, -1, 2))
            s.append(torch.full((1, g[-1].shape[1], 1), float(st)))
        self.register_buffer("grid", torch.cat(g, 1).float())
        self.register_buffer("stride", torch.cat(s, 1))

    def forward(self, image):
        hd = self.model.head
        regs, scs = [], []
        for k, x in enumerate(self.model.backbone(image * 255.0)):
            x = hd.stems[k](x)
            cls = hd.cls_preds[k](hd.cls_convs[k](x))
            f = hd.reg_convs[k](x)
            regs.append(hd.reg_preds[k](f).flatten(2))
            # sigmoid before the concat: both halves then share the 0 to 1 range, so one int8 scale fits
            scs.append(torch.cat((hd.obj_preds[k](f).sigmoid(), cls.sigmoid()), 1).flatten(2))
        raw = torch.cat(regs, 2).permute(0, 2, 1)
        sc = torch.cat(scs, 2).permute(0, 2, 1)
        xy = (raw[..., :2] + self.grid) * self.stride
        wh = torch.exp(raw[..., 2:4]) * self.stride
        boxes = torch.cat([xy - wh / 2, xy + wh / 2], -1)
        best, idx = torch.max(sc[..., 1:], -1)
        return boxes, best * sc[..., 0], idx.to(torch.uint8)


def frame(path, h, w, pad=0):
    """Fit the frame at the top left, the way IMSDK's converter does, with black padding."""
    img = cv2.imread(str(path))
    r = min(w / img.shape[1], h / img.shape[0])
    if r != 1:
        img = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), pad, np.uint8)
    out[:img.shape[0], :img.shape[1]] = img[:h, :w]
    return out


def exact_boxes(model, size, picture, strides=(8, 16, 32)):
    """The quantized ONNX with its box arithmetic in float. The network itself stays w8a8.

    In a full w8a8 graph the box corners share 256 steps, 8.4 px each at 1920 px: too coarse for a card corner
    16 px wide. And IMSDK drops a box that reaches the picture's edge, so boxes are cut 2 px inside it.
    `size` is the height and width of the input, `picture` that of the camera's picture in it, without the padding.
    """
    import onnx
    from onnx import helper, numpy_helper
    g = model.graph
    made = {o: n for n in g.node for o in n.output}

    # The network's own box output is what the first steps of the box arithmetic cut into two.
    todo, seen, raw = ["boxes"], set(), set()
    while todo:
        n = made.get(todo.pop())
        if n is None or n.name in seen:
            continue
        seen.add(n.name)
        if n.op_type in ("Slice", "Split"):
            raw.add(n.input[0])
        else:
            assert n.op_type in ("Add", "Sub", "Mul", "Div", "Exp", "Concat", "QuantizeLinear", "DequantizeLinear"), \
                f"unexpected {n.op_type} in the box arithmetic"
            todo.extend(n.input)
    assert len(raw) == 1, f"the box arithmetic starts at {sorted(raw)}, not at one tensor"

    grid, step = [], []
    for st in strides:
        y, x = np.mgrid[:size[0] // st, :size[1] // st]
        grid.append(np.stack((x.ravel(), y.ravel())) * st)
        step.append(np.full(x.size, st))
    grid, step = np.concatenate(grid, 1).astype(np.float32), np.concatenate(step).astype(np.float32)
    n = step.size
    deep = max(d for d in range(1, 33) if n % d == 0)      # the NPU works in blocks of 32: a table of n x 4 is 3 times slower
    h, w = picture

    def const(name, value, kind=np.float32):
        g.initializer.append(numpy_helper.from_array(np.asarray(value, kind), f"exact_{name}"))
        return f"exact_{name}"

    def add(op, inputs, output, **more):
        g.node.append(helper.make_node(op, inputs, [output], name=f"exact_{output}", **more))
        return output

    for old in ("boxes", "scores"):
        made[old].output[0] = f"{old}_rounded"
    block = add("Reshape", [add("Transpose", [raw.pop()], "raw_rows", perm=[0, 2, 1]), const("block", [1, 4, n // deep, deep], np.int64)], "raw_block")
    zero, two, four, axis = (const(k, [v], np.int64) for k, v in (("i0", 0), ("i2", 2), ("i4", 4), ("i1", 1)))
    middle = add("Add", [add("Mul", [add("Slice", [block, zero, two, axis], "raw_xy"), const("step", step.reshape(1, 1, -1, deep))], "off"),
                         const("cells", grid.reshape(1, 2, -1, deep))], "middle")
    half = add("Mul", [add("Exp", [add("Slice", [block, two, four, axis], "raw_wh")], "grown"), const("half_step", step.reshape(1, 1, -1, deep) / 2)], "half")
    low = add("Max", [add("Sub", [middle, half], "low"), const("edge_low", 2)], "low_cut")
    high = add("Min", [add("Add", [middle, half], "high"), const("edge_high", np.array([w - 2, h - 2]).reshape(1, 2, 1, 1))], "high_cut")
    rows = add("Reshape", [add("Concat", [low, high], "cut", axis=1), const("rows", [1, 4, n], np.int64)], "cut_rows")
    add("Transpose", [rows], "boxes", perm=[0, 2, 1])
    # IMSDK wants float for all three outputs. The class comes from the whole number: the NPU casts bytes to 0.
    add("Relu", ["scores_rounded"], "scores")
    whole = made["class_idx"]
    whole.output[0] = "class_bytes"
    add("Cast", [whole.input[0]], "class_idx", to=onnx.TensorProto.FLOAT)
    next(o for o in g.output if o.name == "class_idx").type.tensor_type.elem_type = onnx.TensorProto.FLOAT

    while True:                                            # what nothing reads any more
        used = {i for k in g.node for i in k.input} | {o.name for o in g.output}
        dead = [k for k in g.node if not any(o in used for o in k.output)]
        if not dead:
            break
        for k in dead:
            g.node.remove(k)
    for t in [t for t in g.initializer if t.name not in used]:
        g.initializer.remove(t)
    onnx.checker.check_model(model)
    return model


def read_zip(path):
    """AI Hub hands out a quantized ONNX as a zip, with the weights in a file beside the graph."""
    import onnx
    with tempfile.TemporaryDirectory() as d:
        zipfile.ZipFile(path).extractall(d)
        return onnx.load(str(next(Path(d).rglob("*.onnx"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--yolox", default="vendor/YOLOX")
    ap.add_argument("--size", type=int, nargs=2, default=(1088, 1920), help="height width")
    ap.add_argument("--picture", type=int, nargs=2, default=(1080, 1920), help="height width of the camera's picture in that input")
    ap.add_argument("--calib", required=True, help="folder of full frames made from TRAINING decks")
    ap.add_argument("--n-calib", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    h, w = a.size
    a.out.mkdir(parents=True, exist_ok=True)
    m = build(a.yolox)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    m.eval()
    ref = copy.deepcopy(m)
    bgr_to_rgb_stem(m)
    net = Exportable(m, h, w).eval()
    files = sorted(Path(a.calib).glob("*.jpg"))
    if (a.check or a.submit) and not files:
        sys.exit(f"no .jpg in {a.calib}: nothing to check or calibrate with")
    if a.check:
        for f in files[:2]:
            bgr = frame(f, h, w)
            with torch.no_grad():
                r = ref(torch.from_numpy(bgr.transpose(2, 0, 1)).float()[None])[0]
                rgb = torch.from_numpy(bgr[..., ::-1].transpose(2, 0, 1).copy()).float()[None] / 255
                b, s, c = net(rgb)
            rs = r[:, 5:].max(-1).values * r[:, 4]
            rb = torch.cat([r[:, :2] - r[:, 2:4] / 2, r[:, :2] + r[:, 2:4] / 2], -1)
            db, ds = (b[0] - rb).abs().max().item(), (s[0] - rs).abs().max().item()
            top = s[0] > 0.3
            same = (c[0].long() == r[:, 5:].argmax(-1))[top].float().mean().item() if top.any() else 1.0
            print(f"{f.name}: box diff {db:.4f} px, score diff {ds:.6f}, class agreement {same:.4f}, "
                  f"{int(top.sum())} anchors over 0.3")
            assert db < 0.1 and ds < 1e-3 and same == 1.0, "the export graph does not match the model"
    traced = torch.jit.trace(net, torch.rand(1, 3, h, w), check_trace=False)
    traced.save(str(a.out / f"{a.out.name}_float.pt"))
    if not a.submit:
        return
    import onnx
    import qai_hub as hub
    dev = hub.Device(attributes="chipset:qualcomm-qcs9075")
    names = "boxes,scores,class_idx"
    log = {"checkpoint": a.ckpt, "input_hw": [h, w]}

    def save():
        (a.out / "aihub_jobs.json").write_text(json.dumps(log, indent=1))

    def fetch(job, path):
        for i in range(12):                                # a finished job's file can lag for a minute
            try:
                return job.get_target_model().download(str(path))
            except Exception as e:                         # noqa: BLE001
                print("retry", i, str(e)[:120], flush=True)
                time.sleep(8)
        raise RuntimeError("download failed")

    spec = {"image": ((1, 3, h, w), "float32")}
    j1 = hub.submit_compile_job(model=traced, input_specs=spec, device=dev, name=f"{a.out.name}-onnx",
                                options=f"--target_runtime onnx --output_names {names}")
    log["onnx_compile_job"] = j1.job_id
    save()
    picks = random.Random(0).sample(files, min(a.n_calib, len(files)))
    log["calibration_images"] = [f.name for f in picks]
    cal = [frame(f, h, w)[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255 for f in picks]
    j2 = hub.submit_quantize_job(model=j1.get_target_model(), calibration_data={"image": cal},
                                 weights_dtype=hub.QuantizeDtype.INT8, activations_dtype=hub.QuantizeDtype.INT8,
                                 name=f"{a.out.name}-w8a8")
    log["quantize_job"] = j2.job_id
    save()
    exact = a.out / f"{a.out.name}_exact.onnx"
    onnx.save(exact_boxes(read_zip(fetch(j2, a.out / f"{a.out.name}_qdq")), a.size, a.picture), str(exact))
    opts = f"--target_runtime tflite --output_names {names} --force_channel_last_input image --quantize_io --quantize_io_type uint8"
    j3 = hub.submit_compile_job(model=str(exact), device=dev, name=f"{a.out.name}-tflite", options=opts)
    log["tflite_compile_job"], log["tflite_compile_options"] = j3.job_id, opts
    save()
    fetch(j3, a.out / f"{a.out.name}_w8a8.tflite")
    pj = hub.submit_profile_job(model=j3.get_target_model(), device=dev, name=f"{a.out.name}-profile")
    log["profile_job"] = pj.job_id                         # farm numbers are for comparison only
    save()
    print("saved", a.out)


if __name__ == "__main__":
    main()
