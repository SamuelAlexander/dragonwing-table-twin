"""The batch scorer on small drawn clips with known answers, and its verdicts on answers made wrong."""
import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts")]
import make_replay as M  # noqa: E402  (also puts the table and tablegen folders on the path)
import score_rounds as S  # noqa: E402
from observe import View  # noqa: E402


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One cheat round and one honest round, scored once from the clips and once from the dump."""
    folder = tmp_path_factory.mktemp("rounds")
    M.write(folder / "set/late_0024", ["late_chip_added"], 24, scale=1 / 3)
    M.write(folder / "set/honest_0004", [None], 4, scale=1 / 3)
    failed = S.main(["--rounds", str(folder / "set"), "--oracle", "--out", str(folder / "a.json"), "--dump", str(folder / "seen")])
    again = S.main(["--from-dump", str(folder / "seen"), "--out", str(folder / "b.json")])
    assert not failed and not again
    return folder, *(json.loads((folder / name).read_text()) for name in ("a.json", "b.json"))


def seen(folder, clip):
    return json.loads(gzip.decompress((folder / f"seen/{clip}.json.gz").read_bytes()))


def test_known_answers_score_full_marks(run):
    _, report, _ = run
    s = report["summary"]
    assert (s["caught"], s["cheat_rounds"], s["false_alerts"], s["honest_rounds"]) == (1, 1, 0, 1)
    assert all(m["passed"] for m in s["marks"].values())
    assert (report["label"], report["hands"]) == ("drawn", "truth") and report["models"].startswith("oracle")
    honest, late = report["clips"]
    assert (honest["verdict"], late["verdict"]) == ("honest", "caught")
    assert abs(late["rewind_error_s"]) <= 0.1 and late["cheat"]["expected_alert"] == late["alerts"][0]["type"]
    for kind in ("corners", "stacks"):
        assert s["reads"][kind]["n"] > 100 and s["reads"][kind]["right"] == 1.0, s["reads"]


def test_the_dump_gives_the_same_score(run):
    _, report, again = run
    assert again["summary"] == report["summary"] and again["hands"] == "truth" and again["from_dump"]
    for a, b in zip(report["clips"], again["clips"]):
        assert {**a, "seconds": 0} == {**b, "seconds": 0}


def test_wrong_answers_are_not_counted_as_caught(run):
    folder, *_ = run
    clip = seen(folder, "late_0024")
    cheat = clip["cheat"]

    def verdict(**change):
        row, record = S.judge({**clip, "cheat": {**cheat, **change}})
        return row, S.summarize([row], [record], [clip["reads"]])
    row, s = verdict(spot=cheat["spot"] % 3 + 1)
    assert (row["verdict"], row["wrong_because"], s["marks"]["caught"]["passed"]) == ("wrong", "type or spot", False)
    row, s = verdict(cheat="card_swap")
    assert (row["verdict"], row["wrong_because"]) == ("wrong", "type or spot")
    row, s = verdict(t_event=cheat["t_event"] - 1.5)
    assert (row["verdict"], row["wrong_because"]) == ("wrong", "time")
    row, s = verdict(t_event=cheat["t_event"] - 0.5)            # caught, but the rewind misses the moment
    assert row["verdict"] == "caught" and s["marks"]["caught"]["passed"] and s["marks"]["rewind"]["passed"] is False
    row, record = S.judge({**clip, "frames": clip["frames"][:30]})
    assert row["verdict"] == "missed"
    row, record = S.judge({**clip, "cheat": None})              # the same alert, with nothing planted
    s = S.summarize([row], [record], [clip["reads"]])
    assert row["verdict"] == "false_alert" and s["marks"]["false_alerts"]["passed"] is False
    assert s["marks"]["caught"]["passed"] is None               # no cheat, nothing to judge


def test_a_clip_that_cannot_be_read_is_not_left_out(run, tmp_path):
    folder, *_ = run
    (tmp_path / "set/broken").mkdir(parents=True)
    (tmp_path / "set/broken/overhead.mp4").write_bytes(b"")
    (tmp_path / "set/honest_0004").symlink_to(folder / "set/honest_0004")
    assert S.main(["--rounds", str(tmp_path / "set"), "--oracle", "--out", str(tmp_path / "r.json")])
    s = json.loads((tmp_path / "r.json").read_text())["summary"]
    assert s["failed_clips"] == ["broken"] and s["honest_rounds"] == 1
    assert {m["passed"] for m in s["marks"].values()} == {None}


def test_reads_are_counted_against_the_truth():
    view = View(M.homography(M.OVERHEAD), M.OVERHEAD.size)
    names = ["9S", "KH", "2D", "3C"]
    boxes = [[name, *M.box(name, 60 * i, 0, 9, 15)[1:]] for i, name in enumerate(names)]
    stacks = [{"x": 100 * i, "y": -195, "chips": ["red", "green"], "visible_side": i != 2} for i in range(4)]
    obs = {"cards": [{"face": "9S", "x": 1, "y": 1, "conf": 0.9}, {"face": "KD", "x": 60, "y": 0, "conf": 0.9},
                     {"face": "2D", "x": 120, "y": 0, "conf": 0.45}, {"face": "AS", "x": 300, "y": 0, "conf": 0.9}],
           "stacks": [{"x": 2, "y": -195, "chips": ["red", "green"]}, {"x": 100, "y": -195, "chips": ["green"]},
                      {"x": 200, "y": -195, "chips": None}, {"x": 400, "y": 0, "chips": ["red"]}]}
    reads = {kind: S.Counter() for kind in S.READS}
    S.count_reads(reads, {"boxes": boxes, "stacks": stacks}, obs, view)
    one_each = {"right": 1, "wrong": 1, "not_sure": 1, "missed": 1, "extra": 1}
    assert reads["corners"] == one_each and reads["stacks"] == one_each
    assert reads["stacks_side_blocked"] == {"not_sure": 1}


def test_shares_match_film():
    import film
    assert (S.SEEN, S.OracleModels.SEEN_SIDE) == (film.SEEN, film.SEEN_SIDE)


def test_an_interrupted_run_goes_on_with_the_missing_clips(run, tmp_path, monkeypatch):
    folder, report, _ = run
    late = folder / "seen/late_0024.json.gz"
    (tmp_path / "seen").mkdir()
    (tmp_path / "seen" / late.name).write_bytes(late.read_bytes())
    read, look = [], S.look
    monkeypatch.setattr(S, "look", lambda path: read.append(path.name) or look(path))
    again = ["--rounds", str(folder / "set"), "--oracle", "--out", str(tmp_path / "c.json"), "--dump", str(tmp_path / "seen")]
    with pytest.raises(SystemExit, match="already holds"):
        S.main(again)
    assert not S.main([*again, "--go-on"]) and read == ["honest_0004"]
    assert json.loads((tmp_path / "c.json").read_text())["summary"] == report["summary"]
    assert sorted(p.name for p in (tmp_path / "seen").iterdir()) == ["honest_0004.json.gz", late.name]
    with pytest.raises(SystemExit, match="another run"):
        S.main([*again, "--go-on", "--commit", "other"])


def test_a_dump_with_found_hands_can_be_scored_with_the_true_ones(run, monkeypatch):
    folder, *_ = run
    clip = seen(folder, "late_0024")
    covered = [{"kind": "hand", "x": 0, "y": 0, "r": 2000}]
    blind = {**clip, "frames": [{**f, "hands": covered, "true_hands": f["hands"]} for f in clip["frames"]]}
    monkeypatch.setattr(S, "hands", "found")
    assert S.judge(blind)[0]["verdict"] == "missed"         # nothing settles under a hand
    monkeypatch.setattr(S, "hands", "truth")
    assert S.judge(blind)[0]["verdict"] == "caught"
