"""Known-answer tests for the diameter measurement at the junctions of the upper body (synthetic data only)."""
import gzip
import io
import json
import pathlib
import sys
import tarfile

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # the worker processes import the module by its name
import confluence_tables as CT
import other_confluences as OC

AC = OC.AC
INDEX = {name: k for k, name in enumerate(OC.GV.CARDIAC, 1)}
AFFINE = np.array([[-1.5, 0, 0, 90.0], [0, 1.5, 0, -40.0], [0, 0, 1.5, -300.0], [0, 0, 0, 1]])


def upper(names, waist=None, gap=0, radius=6.0):
    """Two branches that rise from the top of their parent: a Y in the coronal plane, on a grid of 1.5 mm.

    The waist lies 13 mm above the junction, where the two branches have parted; lower down the other branch would hide it."""
    parent, branch, other = (INDEX[n] for n in names)
    x, y, z = np.meshgrid(np.arange(90) * 1.5, np.arange(30) * 1.5, np.arange(110) * 1.5, indexing="ij")
    v = np.zeros(x.shape, np.uint8)
    top = 80.0
    for code, sign in ((other, 1), (branch, -1)):
        r = np.full(z.shape, radius)
        if waist is not None and code == branch:
            r = np.where(np.abs(z - top - 13) < 3, waist, radius)
        v[((x - 67 - sign * 0.6 * (z - top)) ** 2 / 1.36 + (y - 22) ** 2 <= r ** 2) & (z >= top + gap) & (z < 150)] = code
    v[((x - 67) ** 2 + (y - 22) ** 2 <= 81) & (z < top)] = parent
    return v


@pytest.mark.parametrize("vessel", list(AC.UPPER))
def test_a_wide_junction_shows_no_narrowing_and_a_waist_is_found(vessel):
    names = AC.UPPER[vessel]
    plain = AC.one_grid(upper(names), INDEX, AFFINE, vessel)
    assert plain["path"] and plain["class26"] == "direct"
    assert plain["reference_d_mm"] == pytest.approx(12, abs=0.7) and abs(plain["narrowing_pct"]) < 8
    waist = AC.one_grid(upper(names, waist=3.0), INDEX, AFFINE, vessel)
    assert waist["narrowing_pct"] == pytest.approx(50, abs=9) and waist["lowest_to_label_change_mm"] == pytest.approx(15, abs=5)
    assert waist["narrowing_beyond_pct"] < 15          # the upper edge of the waist reaches just past 20 mm


def test_the_largest_ball_that_passes_measures_the_connection_between_the_labels():
    names = AC.UPPER["left_brachiocephalic_vein"]
    ball = lambda v: AC.one_grid(v, INDEX, AFFINE, "left_brachiocephalic_vein").get("bottleneck_radius_mm")  # noqa: E731
    pinched = upper(names)
    x, y, z = np.meshgrid(np.arange(90) * 1.5, np.arange(30) * 1.5, np.arange(110) * 1.5, indexing="ij")
    pinched[(np.abs(z - 82) < 3) & ((x - 67) ** 2 + (y - 22) ** 2 > 9)] = 0          # a neck of 6 mm where the labels meet
    assert 2 * ball(upper(names)) == pytest.approx(12, abs=1.5) and 2 * ball(pinched) == pytest.approx(6, abs=1.5)
    assert 2 * ball(upper(names, waist=3.0)) == pytest.approx(12, abs=1.5)          # a waist farther up is not a neck between the labels
    assert ball(upper(names, gap=4.5)) is None


def test_a_gap_leaves_no_path_and_an_absent_label_is_named():
    names = AC.UPPER["left_brachiocephalic_vein"]
    out = AC.one_grid(upper(names, gap=4.5), INDEX, AFFINE, "left_brachiocephalic_vein")
    assert out["path"] is False and out["class26"] == "disconnected" and "narrowing_pct" not in out
    v = upper(names)
    v[v == INDEX["superior_vena_cava"]] = 0
    assert AC.one_grid(v, INDEX, AFFINE, "left_brachiocephalic_vein") == {"status": "empty label"}


def test_reversing_the_body_axis_twice_gives_the_same_labels_and_keeps_each_place():
    v = upper(AC.UPPER["left_brachiocephalic_vein"])
    once, affine = AC.reversed_axis(v, AFFINE)
    twice, back = AC.reversed_axis(once, affine)
    assert np.array_equal(twice, v) and np.allclose(back, AFFINE)
    voxel = np.array([10, 7, 20, 1.0])
    mirrored = np.array([10, 7, v.shape[2] - 1 - 20, 1.0])
    assert once[10, 7, v.shape[2] - 21] == v[10, 7, 20]
    assert np.allclose(affine @ mirrored, np.diag([1, 1, -1, 1]) @ (AFFINE @ voxel))
    assert affine[2, 2] > 0


def test_the_same_shape_gives_the_same_result_above_and_below():
    """The iliac measurement on a junction equals the upper-body measurement on its mirror image."""
    v = upper(AC.UPPER["left_brachiocephalic_vein"], waist=3.5)
    above = AC.one_grid(v, INDEX, AFFINE, "left_brachiocephalic_vein")
    lower, affine = AC.reversed_axis(v, AFFINE)
    index = dict(zip(OC.EM2.VEINS, (INDEX[n] for n in AC.UPPER["left_brachiocephalic_vein"])))
    below = AC.one_grid(lower, {**index, "aorta": index["inferior_vena_cava"], "iliac_artery_left": index["iliac_vena_left"],
                                "iliac_artery_right": index["iliac_vena_right"]}, affine, "left_artery")
    assert above == below


def test_kept_label_maps_are_measured_and_named(tmp_path):
    names = AC.UPPER["left_brachiocephalic_vein"]
    data = gzip.compress(nib.Nifti1Image(upper(names), AFFINE).to_bytes())
    with tarfile.open(tmp_path / "v3_000of001.tar", "w") as tar:
        info = tarfile.TarInfo("v3/AMOS/case_1.nii.gz")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    out = tmp_path / "out.jsonl"
    assert OC.main(["labels", "--predictions", str(tmp_path), "--out", str(out)]) == 0
    record = json.loads(out.read_text())
    assert (record["variant"], record["cohort"], record["case"], record["status"]) == ("v3", "AMOS", "case_1", "ok")
    assert record["inference"]["left_brachiocephalic_vein"]["path"] and record["inference"]["brachiocephalic_trunk"] == {"status": "empty label"}


def record(case, narrowing, status="measured", path=True):
    v = {"status": status} if status != "measured" else {"status": status, "path": path, **({"narrowing_pct": narrowing, "reference_d_mm": 14.0, "minimum_d_mm": 14.0 - 0.14 * narrowing, "lowest_to_label_change_mm": 1.0 if narrowing > 50 else 9.0} if path else {})}
    return {"cohort": "AMOS", "case": case, "participant": f"AMOS:{case}", "status": "ok", "native": {"left_brachiocephalic_vein": v}}


def test_the_summary_counts_each_examination_in_its_own_denominator():
    rows = [record(f"c{k}", k) for k in range(30)] + [record("wide", 80.0), record("open", 0, path=False), record("none", 0, status="empty label")]
    d = CT.frame(rows, "native")
    q = {r["quantity"]: r for r in CT.summarize(d, "native")}
    assert (q["no path"]["events"], q["no path"]["n"]) == (1, 32)
    assert (q["narrowing above 50 percent"]["events"], q["narrowing above 50 percent"]["n"]) == (1, 31)
    assert (q["no path or narrowing above 50 percent"]["events"], q["no path or narrowing above 50 percent"]["n"]) == (2, 32)
    assert q["narrowest point within 3 mm of a label boundary"]["events"] == 1 and q["narrowing_pct"]["median"] == 15
    left = pd.DataFrame([{"cohort": "AMOS", "case": f"c{k}", "left": k + 60.0} for k in range(25)] + [{"cohort": "AMOS", "case": "open", "left": 70.0}])
    paired = {r["quantity"]: r for r in CT.against_the_left_iliac_vein(d, left, "native")}
    assert paired["left iliac vein minus this junction, same examinations"]["median"] == pytest.approx(60) and paired["narrowing_pct, same examinations"]["n"] == 25


def test_failed_and_repeated_records_are_refused(tmp_path):
    good, bad = record("a", 5.0), {**record("b", 5.0), "status": "failed"}
    for rows in ([good, good], [good, bad]):
        (tmp_path / "x.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        with pytest.raises(ValueError):
            CT.records(tmp_path / "x.jsonl")
