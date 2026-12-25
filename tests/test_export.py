"""The exported model's last step: exact boxes, cut just inside the picture's edge."""
import sys
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto as T, helper as H, numpy_helper as N  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_aihub import exact_boxes  # noqa: E402

SIZE, COUNT = (64, 96), 12 * 8 + 6 * 4 + 3 * 2             # boxes at strides 8, 16 and 32


@pytest.fixture
def model():
    """A network that hands its input through, with box arithmetic rounded to 8 px, named as in AI Hub's files."""
    k = {f"i{v}": N.from_array(np.array([v]), f"i{v}") for v in (0, 1, 2, 4, 5, 6)}
    nodes = [H.make_node("Slice", ["image", "i0", "i4", "i2"], ["raw"], name="net"),
             H.make_node("Slice", ["raw", "i0", "i2", "i2"], ["xy"], name="cut1"),
             H.make_node("Slice", ["raw", "i2", "i4", "i2"], ["wh"], name="cut2"),
             H.make_node("Exp", ["wh"], ["size"], name="exp"),
             H.make_node("Concat", ["xy", "size"], ["whole"], name="cat", axis=-1),
             H.make_node("QuantizeLinear", ["whole", "eight", "zero"], ["q"], name="q"),
             H.make_node("DequantizeLinear", ["q", "eight", "zero"], ["boxes"], name="d"),
             H.make_node("Slice", ["image", "i4", "i5", "i2"], ["score"], name="cut3"),
             H.make_node("Squeeze", ["score", "i2"], ["scores"], name="sq"),
             H.make_node("Slice", ["image", "i5", "i6", "i2"], ["kind"], name="cut4"),
             H.make_node("Squeeze", ["kind", "i2"], ["kinds"], name="sq2"),
             H.make_node("Cast", ["kinds"], ["whole_class"], name="cast1", to=T.INT64),
             H.make_node("Cast", ["whole_class"], ["class_idx"], name="cast2", to=T.UINT8)]
    f = H.make_tensor_value_info
    g = H.make_graph(nodes, "g", [f("image", T.FLOAT, [1, COUNT, 6])],
                     [f("boxes", T.FLOAT, [1, COUNT, 4]), f("scores", T.FLOAT, [1, COUNT]), f("class_idx", T.UINT8, [1, COUNT])],
                     [*k.values(), N.from_array(np.float32(8), "eight"), N.from_array(np.int8(0), "zero")])
    return H.make_model(g, opset_imports=[H.make_opsetid("", 21)], ir_version=9)


def test_boxes_are_exact_and_stay_inside_the_picture(model):
    raw = np.random.default_rng(1).normal(0, 1, (1, COUNT, 6)).astype(np.float32)
    raw[..., 4], raw[..., 5] = np.abs(raw[..., 4]), np.arange(COUNT) % 56
    boxes, scores, kinds = ort.InferenceSession(exact_boxes(model, SIZE, (60, 96)).SerializeToString()).run(None, {"image": raw})
    want, i = [], 0
    for st in (8, 16, 32):
        for y in range(SIZE[0] // st):
            for x in range(SIZE[1] // st):
                a, b, c, d = map(float, raw[0, i, :4])
                mx, my, hw, hh = (x + a) * st, (y + b) * st, np.exp(c) * st / 2, np.exp(d) * st / 2
                want.append([max(mx - hw, 2), max(my - hh, 2), min(mx + hw, 94), min(my + hh, 58)])
                i += 1
    assert np.abs(boxes[0] - want).max() < 0.001
    assert np.array_equal(scores, raw[..., 4]) and np.array_equal(kinds, raw[..., 5]) and kinds.dtype == np.float32


def test_unknown_box_arithmetic_is_refused(model):
    next(n for n in model.graph.node if n.name == "exp").op_type = "Softplus"
    with pytest.raises(AssertionError, match="Softplus"):
        exact_boxes(model, SIZE, (60, 96))
