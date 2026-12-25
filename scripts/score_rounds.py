"""Score the whole chain on rendered rounds: detector, stack reader and ledger, as the app runs them.

    python scripts/score_rounds.py --rounds DIR --models runs --yolox vendor/YOLOX --out r.json --dump seen
    python scripts/score_rounds.py --rounds DIR --oracle --out r.json       # known answers, tests this script
    python scripts/score_rounds.py --from-dump seen --out r.json            # the ledger again, without networks

DIR is what `scripts/tablegen/film.py set` writes: one folder per round with overhead.mp4, side.mp4 and
truth.json. Hands come from the truth, because there is no hand detector yet. The marks are those of results/MARKS.md,
"Whole chain on rendered rounds". A cheat counts as caught by the rule of table/sim.py: right type, right spot,
and dated within 1 s. This is never the real-table result.

Reads are compared with the truth on settled frames only: no hand or arm in the picture, nothing held.
"""
import argparse
import gzip
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import cv2

SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPTS / "app"), str(SCRIPTS / "table")]
import sim  # noqa: E402
from hands import HandFinder  # noqa: E402
from layout import Layout  # noqa: E402
from ledger import ALERTS, Config, Ledger  # noqa: E402
from observe import CHIP_BOX_MM, INDEX_BOX_MM, Observer, OracleModels, TorchModels  # noqa: E402
from server import Replay  # noqa: E402

SEEN = 0.5                          # a stack counts from this visible share up, as in film.py (a test compares them)
READS = ("corners", "stacks", "stacks_side_blocked")
models = None                       # one set of networks per process
hands = "truth"                     # or "found", by the hand finder


# ---- from a clip to what the ledger reads

def load_models(folder, yolox, conf, alone, hands_from="truth"):
    global models, hands
    hands = hands_from
    if not alone:
        cv2.setNumThreads(1)
    models = TorchModels(folder, yolox, conf) if folder else OracleModels()


def look(folder):
    """One clip through the networks: every frame's observation, the clip's truth and the read counts."""
    source = Replay(folder)
    truth = source.truth
    if truth.get("layout", Layout().to_dict()) != Layout().to_dict():
        raise ValueError("this clip was filmed with another table layout than the app uses")
    find = HandFinder(source.views["overhead"]).look if hands == "found" else lambda f: f.truth["hands"]
    observer = Observer(source.views["overhead"], source.views["side"], models, find)
    seen, reads = [], {kind: Counter() for kind in READS}
    for frame in source.frames():
        if frame.side is None:
            raise ValueError(f"side.mp4 ends at frame {frame.n}")
        obs = observer.observe(frame)
        if hands == "found":
            obs["true_hands"] = frame.truth["hands"]
        seen.append(obs)
        if settled(truth["frames"][frame.n]):
            reads["settled_frames"] = reads.get("settled_frames", 0) + 1
            count_reads(reads, frame.truth, obs, source.views["overhead"])
    if len(seen) != len(truth["frames"]):
        raise ValueError(f"overhead.mp4 has {len(seen)} frames, truth.json has {len(truth['frames'])}")
    return {"clip": Path(folder).name, "seed": truth["seed"], "data": truth["data"], "cheat": truth["cheat"],
            "odd": truth.get("honest_but_odd", []), "reads": reads, "frames": seen}


def settled(truth):
    return not truth["hands"] and not any(item.get("held") for item in truth["cards"] + truth["stacks"])


def nearest(items, x, y, within):
    item = min(items, key=lambda i: math.hypot(i["x"] - x, i["y"] - y), default=None)
    return item if item and math.hypot(item["x"] - x, item["y"] - y) < within else None


def count_reads(reads, truth, obs, view):
    """`missed`: nothing was reported there. `extra`: a read where the truth has nothing to see."""
    corners = []
    for name, x, y, w, h in truth["boxes"]:
        if name != "back" and not name.startswith("chip_"):
            x, y = view.mm(x + w / 2, y + h / 2)
            corners.append({"x": x, "y": y})
            read = nearest(obs["cards"], x, y, INDEX_BOX_MM)
            reads["corners"]["missed" if read is None else "not_sure" if read["conf"] < Config.min_conf
                             else "right" if read["face"] == name else "wrong"] += 1
    reads["corners"]["extra"] += sum(not nearest(corners, c["x"], c["y"], INDEX_BOX_MM) for c in obs["cards"])
    for s in truth["stacks"]:
        if s.get("visible", 1) >= SEEN:
            read = nearest(obs["stacks"], s["x"], s["y"], CHIP_BOX_MM)
            answer = ("missed" if read is None else "not_sure" if read["chips"] is None
                      else "right" if read["chips"] == s["chips"] else "wrong")
            reads["stacks"][answer] += 1
            if s.get("visible_side", 1) < OracleModels.SEEN_SIDE:
                reads["stacks_side_blocked"][answer] += 1
    reads["stacks"]["extra"] += sum(not nearest(truth["stacks"], s["x"], s["y"], CHIP_BOX_MM) for s in obs["stacks"])


def shares(reads):
    out = {"settled_frames": reads.get("settled_frames", 0)}
    for kind in READS:
        n = sum(reads[kind].get(k, 0) for k in ("right", "wrong", "not_sure", "missed"))
        out[kind] = {"n": n, **{k: round(reads[kind].get(k, 0) / n, 4) if n else None
                                for k in ("right", "wrong", "not_sure", "missed")}}
        if kind != "stacks_side_blocked":
            out[kind]["extra_reads"] = reads[kind].get("extra", 0)
    return out


# ---- from there to a verdict

def judge(seen):
    """The ledger on one clip. Returns the clip's line for the report and its record for sim.score."""
    ledger, events, cheat = Ledger(Layout()), [], seen["cheat"]
    for obs in seen["frames"]:
        true = obs.get("true_hands") if hands == "truth" else None
        events += ledger.step(obs if true is None else {**obs, "hands": true})
    record = {"table": seen["clip"], "round": seen["seed"], "cheat": cheat and cheat["cheat"], "truth": cheat,
              "odd": seen["odd"], "alerts": [e for e in events if e["type"] in ALERTS],
              "notes": [e for e in events if e["type"] not in ALERTS]}
    verdict, error, spare = sim.judge(record)
    row = {"clip": seen["clip"], "seed": seen["seed"], "data": seen["data"],
           "cheat": cheat and {"cheat": cheat["cheat"], "expected_alert": sim.CHEATS[cheat["cheat"]],
                               "spot": cheat["spot"], "t_event": cheat["t_event"]},
           "verdict": "false_alert" if verdict == "honest" and spare else verdict,
           "rewind_error_s": None if error is None else round(error, 4)}
    if verdict == "wrong":
        named = any((a["type"], a["spot"]) == (sim.CHEATS[cheat["cheat"]], cheat["spot"]) for a in record["alerts"])
        row["wrong_because"] = "time" if named else "type or spot"
    row.update(alerts=record["alerts"], extra_alerts=len(spare) if verdict == "caught" else 0,
               notes=[(n["spot"], round(n["t_event"], 2), n["detail"]["note"]) for n in record["notes"]],
               frames=len(seen["frames"]), reads=shares(seen["reads"]))
    return row, record


def score_clip(path, dump, setup):
    """One clip folder, or one dumped clip. A clip that can't be scored gives its error in place of a record."""
    path, began = Path(path), time.time()
    try:
        if path.suffix == ".gz":
            seen = json.loads(gzip.decompress(path.read_bytes()))
        else:
            seen = look(path)
            if dump:
                text = json.dumps({"setup": setup, **seen}, separators=(",", ":"))
                part = Path(dump) / f"{path.name}.part"         # whole or not at all, for --go-on
                part.write_bytes(gzip.compress(text.encode()))
                part.replace(Path(dump) / f"{path.name}.json.gz")
        row, record = judge(seen)
        return {**row, "seconds": round(time.time() - began, 1)}, record, seen["reads"]
    except (Exception, SystemExit) as error:        # Replay ends the program when a file is missing
        return {"clip": path.name, "verdict": "failed", "error": f"{type(error).__name__}: {error}"}, None, None


def summarize(rows, records, reads):
    s, failed = sim.score(records), [r["clip"] for r in rows if r["verdict"] == "failed"]
    planted, caught, honest, false = s["cheat_rounds"], s["caught"], s["honest_rounds"], s["false_alarms"]
    close = s["t_event_error_s"]["within_0.2_s"] if caught else 0
    total = {kind: sum((Counter(r[kind]) for r in reads), Counter()) for kind in READS}
    total["settled_frames"] = sum(r.get("settled_frames", 0) for r in reads)

    def mark(text, n, of, passed):                  # None: not judged, nothing to count or a clip is missing
        return {"mark": text, "count": n, "of": of, "passed": bool(passed) if of and not failed else None}
    return {
        "clips": len(rows), "failed_clips": failed, "cheat_rounds": planted, "caught": caught,
        "caught_percent": s["caught_percent"] if planted else None,
        "by_cheat": {k: v for k, v in s["by_cheat"].items() if v["planted"]},
        "right_type_and_spot_but_over_1_s_off": sum(r.get("wrong_because") == "time" for r in rows),
        "honest_rounds": honest, "false_alerts": false,
        "honest_rounds_with_a_false_alert": sum(r["verdict"] == "false_alert" for r in rows),
        "extra_alerts_in_caught_rounds": s["extra_alerts_in_cheat_rounds"],
        "rewind_error_s": s["t_event_error_s"] or None, "alert_delay_s": s["alert_delay_s"] or None,
        "within_0.2_s_percent": round(100 * close / caught, 2) if caught else None, "reads": shares(total),
        "marks": {
            "caught": mark("at least 80 % of cheats caught with the right type and spot",
                           caught, planted, 10 * caught >= 8 * planted),
            "false_alerts": mark("at most 1 false alert in 10 honest hands", false, honest, 10 * false <= honest),
            "rewind": mark("the rewind lands within 0.2 s for at least 90 % of the caught cheats",
                           close, caught, 10 * close >= 9 * caught)}}


# ---- the run

def commit():
    """The code's commit, with "+changes" when tracked files differ from it. None without a git repo."""
    def git(*args):
        return subprocess.run(["git", "-C", str(SCRIPTS), *args], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD") + ("+changes" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def checkpoint(path):
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return {"path": str(path), "sha1": hashlib.sha1(Path(path).read_bytes()).hexdigest(),
            "epoch": saved.get("epoch"), **({"level": saved["level"]} if "level" in saved else {})}


def describe(a):
    """What made the reads: goes into the report and into every dumped clip."""
    setup = {"command": "python " + " ".join(sys.argv), "git_commit": a.commit or commit(), "hands": a.hands,
             "models": "oracle: known answers, says nothing about the networks" if a.oracle else str(a.models)}
    if a.models:
        from stack_net import device
        setup.update(device=device(), detector_conf=a.conf, detector=checkpoint(Path(a.models) / "s/last.pth"),
                     stack_reader=checkpoint(Path(a.models) / "stack/last.pth"))
    return setup


def line(row):
    if row["verdict"] == "failed":
        return f"{row['clip']}: FAILED, {row['error']}"
    c, k = row["reads"]["corners"], row["reads"]["stacks"]
    alerts = ", ".join(f"{a['type']} at {a['spot']}, {a['t_event']:.2f} s" for a in row["alerts"]) or "no alert"
    error = "" if row["rewind_error_s"] is None else f" ({row['rewind_error_s']:+.3f} s)"
    return (f"{row['clip']}: {row['verdict']}{error}; {alerts}; right/wrong corners {c['right']}/{c['wrong']},"
            f" stacks {k['right']}/{k['wrong']}; {row['frames']} frames in {row['seconds']} s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rounds", type=Path, metavar="DIR", help="folder with one folder per round")
    brain = ap.add_mutually_exclusive_group(required=True)
    brain.add_argument("--oracle", action="store_true", help="known answers in place of the networks")
    brain.add_argument("--models", metavar="DIR", help="folder with s/last.pth and stack/last.pth")
    brain.add_argument("--from-dump", type=Path, metavar="DIR", help="score what an earlier run saved with --dump")
    ap.add_argument("--hands", choices=["truth", "found"],
                    help="found: by the hand finder. The default is the truth, or what a dump was made with")
    ap.add_argument("--yolox", default=str(SCRIPTS.parent / "vendor/YOLOX"), help="YOLOX source, for --models")
    ap.add_argument("--conf", type=float, default=0.4, help="lowest detector score, 0.4 in the app")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dump", type=Path, metavar="DIR", help="save every frame's observation, one .json.gz per clip")
    ap.add_argument("--jobs", type=int, default=1, help="clips at a time; each process loads its own networks")
    ap.add_argument("--limit", type=int, help="only the first so many clips, by name")
    ap.add_argument("--commit", help="the code's git commit, where the code was copied without its .git")
    ap.add_argument("--go-on", action="store_true", help="with --dump: clips that this same run has dumped before are not read again")
    a = ap.parse_args(argv)
    if a.from_dump:
        if a.rounds or a.dump:
            ap.error("--from-dump goes without --rounds and --dump")
        clips = sorted(a.from_dump.glob("*.json.gz"))
    elif not a.rounds:
        ap.error("--rounds DIR is needed")
    else:                           # a clip without its truth.json counts too: it was not finished
        clips = sorted(p for p in a.rounds.iterdir() if any((p / n).is_file() for n in ("truth.json", "overhead.mp4")))
    found, clips = len(clips), clips[:a.limit]
    if not clips:
        raise SystemExit(f"no clips in {a.from_dump or a.rounds}")
    if a.from_dump:
        setups = [json.loads(gzip.decompress(p.read_bytes()))["setup"] for p in clips]
        if any(s != setups[0] for s in setups):
            raise SystemExit(f"{a.from_dump} mixes clips of different runs")
        a.hands = a.hands or setups[0]["hands"]
        if a.hands == "found" and setups[0]["hands"] != "found":
            ap.error("this dump has no found hands")
        setup = {**setups[0], "hands": a.hands, "from_dump": str(a.from_dump), "scored_by": {
            "command": "python " + " ".join(sys.argv), "git_commit": a.commit or commit()}}
    else:
        a.hands = a.hands or "truth"
        setup = describe(a)
    if a.dump:
        a.dump.mkdir(parents=True, exist_ok=True)
        old = {p.name[:-len(".json.gz")]: p for p in a.dump.glob("*.json.gz")}
        if old and not a.go_on:
            raise SystemExit(f"{a.dump} already holds dumped clips: give an empty folder, or --go-on")
        if any(json.loads(gzip.decompress(p.read_bytes()))["setup"] != setup for p in old.values()):
            raise SystemExit(f"{a.dump} holds clips of another run")
        clips = [old.get(p.name, p) for p in clips]
    a.out.parent.mkdir(parents=True, exist_ok=True)

    began, done = time.time(), []
    starter = (a.models, a.yolox, a.conf, a.jobs == 1, a.hands)
    if a.jobs == 1:
        load_models(*starter)
        for clip in clips:
            done.append(score_clip(clip, a.dump, setup))
            print(line(done[-1][0]), flush=True)
    else:                           # "spawn": a forked process can't use the graphics card
        with ProcessPoolExecutor(a.jobs, get_context("spawn"), load_models, starter) as pool:
            for job in as_completed([pool.submit(score_clip, clip, a.dump, setup) for clip in clips]):
                done.append(job.result())
                print(line(done[-1][0]), flush=True)
    done.sort(key=lambda d: d[0]["clip"])
    rows = [row for row, _, _ in done]
    summary = summarize(rows, [r for _, r, _ in done if r], [q for _, _, q in done if q])
    label = ", ".join(sorted({r["data"] for r in rows if "data" in r})) or None
    report = {"label": label, **setup, "clips_found": found, "ledger_settings": asdict(Config()),
              "match_window_s": sim.MATCH_S, "run_seconds": round(time.time() - began, 1),
              "summary": summary, "clips": rows}
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"{str(label).upper()}, hands: {setup['hands']}, models: {setup['models']}")
    for m in summary["marks"].values():
        print(f"  {'not judged' if m['passed'] is None else 'PASS' if m['passed'] else 'FAIL'}: {m['mark']}:"
              f" {m['count']} of {m['of']}")
    if setup["git_commit"] is None:
        print("  no git repo here: give --commit, so the report names its code")
    return bool(summary["failed_clips"]) or any(m["passed"] is False for m in summary["marks"].values())


if __name__ == "__main__":
    sys.exit(main())
