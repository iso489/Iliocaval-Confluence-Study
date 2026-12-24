"""The comparison of the two outlines of the lumen, with and without the edge of the spine (synthetic data only)."""
import json
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(pathlib.Path(__file__).parent)]
import ct_lumen as CL  # noqa: E402
import outline_check as OC  # noqa: E402

S = np.arange(-30.0, 60.5, 0.5)


def record(case, narrow, reference=12.0, artery=12.0):
    """A vessel with `reference` mm farther along and `narrow` mm at the junction on the CT. The mask is pinched to 3 mm there."""
    def vessel(at_junction, mask):
        near = np.abs(S) <= 3
        out = {"state": "measured", "s_mm": S.tolist(), "junction_mm": 0.0}
        for kind, value in (("mask", mask), ("ct", at_junction), ("strict", at_junction - 0.5)):
            for width in ("area", "inner", "local", "front"):
                far = reference if kind != "strict" else reference - 0.5
                out[f"{kind}_{width}_mm"] = np.where(near, value, far).tolist()
        return out
    return {"cohort": "autoPET", "case": case, "status": "ok", "vein": vessel(narrow, 3.0), "artery": vessel(artery, 12.0)}


@pytest.fixture()
def runs(monkeypatch):
    """The two places of a record are given, so that only the comparison is tested here."""
    s = np.abs(S)
    monkeypatch.setattr(CL, "places", lambda r, width: {"narrowest": int(np.argmin(s)), "near": s <= 10, "beyond": (S >= 20) & (S <= 40)})
    before = [record("a", 9.0), record("b", 6.6), record("c", 12.0)]
    after = [record("a", 8.4), record("b", 5.4), record("c", 12.0)]
    return before, after


def rows(table, **what):
    d = table
    for k, v in what.items():
        d = d[d[k].eq(v)]
    return d.set_index("quantity").value.to_dict()


def test_the_change_and_the_veins_that_cross_one_half_are_counted(runs):
    table = OC.compare_runs(*runs)
    v = rows(table, vessel="vein", threshold="midpoint")
    assert v["examinations"] == 3
    assert v["narrowing, first outline"] == pytest.approx(25.0) and v["narrowing, second outline"] == pytest.approx(30.0)      # 25, 45, 0 and 30, 55, 0
    assert v["largest change"] == pytest.approx(10.0)
    assert v["narrowed above 50 percent, first outline"] == 0 and v["narrowed above 50 percent, second outline"] == 1 and v["changed side of 50 percent"] == 1
    a = rows(table, vessel="artery", threshold="midpoint")
    assert a["largest change"] == 0 and a["changed side of 50 percent"] == 0


def test_the_two_runs_must_hold_the_same_examinations(runs):
    before, after = runs
    with pytest.raises(ValueError, match="same examinations"):
        OC.compare_runs(before, after[:2])
    with pytest.raises(ValueError, match="failed"):
        OC.compare_runs(before, [*after[:2], {**after[2], "status": "failed", "error": "x"}])
    with pytest.raises(ValueError, match="twice"):
        OC.compare_runs([*before, before[0]], after)


def test_a_vein_measured_in_one_run_only_is_counted_and_left_out(runs):
    before, after = runs
    after = [after[0], after[1], {**after[2], "vein": {"state": "no lumen at the path"}}]
    v = rows(OC.compare_runs(before, after), vessel="vein", threshold="midpoint")
    assert v["examinations"] == 2 and v["measured with one outline only"] == 1


def test_files_with_and_without_compression_are_read(tmp_path, runs):
    import gzip
    before, after = runs
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in before))
    with gzip.open(tmp_path / "b.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in after)
    OC.main(["--first", str(tmp_path / "a.jsonl"), "--second", str(tmp_path / "b.jsonl.gz"), "--out", str(tmp_path / "t.csv")])
    text = (tmp_path / "t.csv").read_text()
    assert text.startswith("vessel,threshold,quantity,value") and "vein,strict,largest change," in text
