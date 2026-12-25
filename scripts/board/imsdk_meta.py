"""Read and write IMSDK object-detection metadata (the `text/x-raw` stream).

`qtimlpostprocess` emits one text buffer per frame and `qtiobjtracker` adds a
`tracking-id` to every box. Each buffer holds a serialized GstValueList with one
`ObjectDetection` GstStructure, whose `bounding-boxes` field is an array of
per-object structures, each serialized (and escaped) once more inside it:

    { (structure)"ObjectDetection\\,\\ timestamp\\=\\(guint64\\)50966666666\\, ...
      bounding-boxes\\=\\(structure\\)\\<\\ \\"person\\\\\\,\\\\\\ confidence ..." }

Unescaped, one box reads:

    person, confidence=(double)92.48, color=(uint)16711935, id=(uint)256,
    rectangle=(float)< 0.116, 0.170, 0.288, 0.813 >, tracking-id=(uint)29;

`rectangle` is (x, y, width, height), normalized to [0, 1]; `color` is 0xRRGGBBAA.
The parser is plain Python (no GStreamer import), so the analytics can be tested
on any machine; `serialize()` writes the same format back, so Python can relabel
or recolor boxes before `qtimetamux` and `qtivoverlay` draw them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Characters GStreamer leaves unescaped when it serializes a string
# (gst_value_serialize_string): letters, digits and _-+/:.
_SAFE = re.compile(r"[A-Za-z0-9_\-+/:.]")
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')
_FIELD = re.compile(r"([A-Za-z][\w\-]*)=\(([\w]+)\)(<[^>]*>|[^,;]+)")


def _unescape(s: str) -> str:
    """Drops one level of backslash escaping."""
    return re.sub(r"\\(.)", r"\1", s)


def _escape(s: str) -> str:
    """Adds one level of GStreamer string escaping."""
    return "".join(c if _SAFE.match(c) else "\\" + c for c in s)


@dataclass
class Box:
    """One detected (and possibly tracked) object, coordinates normalized 0-1."""

    label: str
    confidence: float
    x: float
    y: float
    w: float
    h: float
    track_id: int | None = None
    color: int = 0x00FF00FF   # 0xRRGGBBAA
    det_id: int = 0           # per-frame object id assigned by postprocess

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def bottom(self) -> float:
        return self.y + self.h


@dataclass
class Frame:
    """All boxes for one video frame."""

    timestamp_ns: int
    boxes: list[Box] = field(default_factory=list)


def _parse_box(text: str) -> Box | None:
    label, _, rest = text.partition(",")
    fields = {k: (t, v.strip()) for k, t, v in _FIELD.findall(rest)}
    if "rectangle" not in fields:
        return None
    x, y, w, h = (float(v) for v in fields["rectangle"][1].strip("<> ").split(","))
    tid = fields.get("tracking-id")
    return Box(
        label=label.strip(),
        confidence=float(fields.get("confidence", ("", "0"))[1]),
        x=x, y=y, w=w, h=h,
        track_id=int(tid[1]) if tid else None,
        color=int(fields.get("color", ("", str(0x00FF00FF)))[1]),
        det_id=int(fields.get("id", ("", "0"))[1]),
    )


def parse(payload: bytes | str) -> Frame:
    """Parses one text buffer from qtimlpostprocess / qtiobjtracker."""
    if isinstance(payload, bytes):
        payload = payload.rstrip(b"\x00").decode("utf-8", "replace")
    m = _QUOTED.search(payload)
    if not m:
        return Frame(0)
    det = _unescape(m.group(1))       # the ObjectDetection structure
    ts = re.search(r"timestamp=\(guint64\)(\d+)", det)
    frame = Frame(int(ts.group(1)) if ts else 0)
    bb = det.find("bounding-boxes=(structure)<")
    if bb >= 0:
        for q in _QUOTED.finditer(det, bb):
            box = _parse_box(_unescape(q.group(1)))
            if box:
                frame.boxes.append(box)
    return frame


def _box_text(b: Box) -> str:
    s = (f"{b.label}, confidence=(double){b.confidence}, color=(uint){b.color}, "
         f"id=(uint){b.det_id}, rectangle=(float)< {b.x}, {b.y}, {b.w}, {b.h} >")
    if b.track_id is not None:
        s += f", tracking-id=(uint){b.track_id}"
    return s + ";"


def serialize(frame: Frame) -> bytes:
    """Writes a Frame back in the format qtimetamux accepts (NUL-terminated)."""
    if frame.boxes:
        boxes = "(structure)< " + ", ".join(f'"{_escape(_box_text(b))}"'
                                            for b in frame.boxes) + " >"
    else:
        boxes = "(int)<  >"
    det = (f"ObjectDetection, timestamp=(guint64){frame.timestamp_ns}, "
           f"sequence-index=(uint)1, sequence-num-entries=(uint)1, "
           f"bounding-boxes={boxes};")
    return f'{{ (structure)"{_escape(det)}" }}'.encode() + b"\x00"


def label_safe(text: str) -> str:
    """Labels travel inside escaped structures; keep them to safe characters."""
    return re.sub(r"[^A-Za-z0-9_\-+/:.]", ".", text)
