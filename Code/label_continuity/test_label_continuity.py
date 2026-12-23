"""Known-answer tests for the public checking tool, and its agreement with the code of the article (synthetic data only)."""
import csv
import importlib.util
import json
import pathlib

import nibabel as nib
import numpy as np
import pytest

CODE = pathlib.Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LC = _load("label_continuity", CODE / "label_continuity" / "label_continuity.py")
AC = _load("arterial_control", CODE / "phase1_characterize" / "label_boundaries" / "arterial_control.py")
EM2 = AC.EM2
AFFINE = np.diag([1.5, 1.5, 1.5, 1.0])
IVC, LEFT, RIGHT = (LC.LABELS[n] for n in ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right"))


def confluence(gap_planes=0, neck_mm=None, seed=0):
    """A trunk that divides into two branches at 120 mm; optional gap below the trunk, or a neck of the left branch just below it."""
    x, y, z = np.meshgrid(*[np.arange(n) * 1.5 for n in (70, 40, 130)], indexing="ij")
    v = np.zeros(x.shape, np.uint8)
    for label, side in ((RIGHT, -1), (LEFT, 1)):            # the left branch is drawn last and stays whole
        radius = np.full_like(z, 6.0)
        if neck_mm is not None and side == 1:
            radius[z > 105] = neck_mm / 2
        v[((x - 52.5 - side * np.clip((120 - z) * 0.35, 0, None)) ** 2 + (y - 30) ** 2 <= radius ** 2) & (z < 120)] = label
    if neck_mm is not None:                      # the right branch ends lower, so the left one alone carries the path
        v[(v == RIGHT) & (z > 90)] = 0
    v[((x - 52.5) ** 2 + (y - 30) ** 2 <= 100.0) & (z >= 120 + 1.5 * gap_planes)] = IVC
    if seed:
        rng = np.random.default_rng(seed)
        v[rng.random(v.shape) < 0.02 * (v > 0)] = 0
        v[tuple(rng.integers(0, n, 12) for n in v.shape)] = RIGHT
    return v


def pair(volume, first=IVC, second=LEFT, through=RIGHT, diameter=True, affine=AFFINE):
    return LC.check(volume == first, volume == second, volume == through, affine, diameter)


def test_labels_that_meet_are_joined_and_a_wide_junction_is_not_flagged():
    out = pair(confluence())
    assert out["status"] == "joined" and out["direct"] and out["gap_mm"] == 0 and out["flag"] == "" and out["narrowing_pct"] < 50


@pytest.mark.parametrize("planes", [1, 3])
def test_a_gap_has_its_width_and_is_flagged(planes):
    out = pair(confluence(gap_planes=planes))
    assert out["status"] == "apart" and not out["direct"] and out["gap_mm"] == pytest.approx(1.5 * planes) and out["flag"] == "review"
    assert out["end_mm"] == pytest.approx(1.5 * (129 - 80 - planes)) and "narrowing_pct" not in out


def test_a_narrow_neck_at_the_change_of_label_is_flagged_and_one_farther_along_is_not():
    near = pair(confluence(neck_mm=3.5))
    assert near["status"] == "joined" and near["narrowing_pct"] > 50 and near["change_mm"] <= 3 and near["flag"] == "review"
    v = confluence()
    x, y, z = np.meshgrid(*[np.arange(n) * 1.5 for n in v.shape], indexing="ij")
    center = 52.5 + (120 - z) * 0.35
    v[(v == LEFT) & (z > 104) & (z < 110) & ((x - center) ** 2 + (y - 30) ** 2 > 1.8 ** 2)] = 0        # 10 to 16 mm below the change
    v[(v == RIGHT) & (z > 90)] = 0
    far = pair(v)
    assert far["status"] == "joined" and far["narrowing_pct"] > 50 and far["change_mm"] > 3 and far["flag"] == ""


def test_a_path_through_the_other_side_is_joined_but_not_direct():
    v = confluence()
    z = np.arange(v.shape[2])
    v[(v == LEFT) & (z >= 70)] = 0
    v[28:52, 17:24, 66:70][v[28:52, 17:24, 66:70] == 0] = RIGHT      # the right label runs across to the left one
    out = pair(v)
    assert out["status"] == "joined" and not out["direct"] and out["gap_mm"] == 0


def test_an_absent_label_is_named_and_not_flagged():
    v = confluence()
    v[v == LEFT] = 0
    out = pair(v)
    assert out["status"] == "absent" and "second" in out["note"] and "flag" not in out


@pytest.mark.parametrize("seed", range(1, 5))
@pytest.mark.parametrize("planes,neck", [(0, None), (2, None), (0, 4.0)])
def test_the_tool_gives_the_same_numbers_as_the_code_of_the_article(seed, planes, neck):
    v, spacing = confluence(planes, neck, seed), np.array([0.9, 0.9, 2.0]) if seed % 2 else np.array([1.5, 1.5, 1.5])
    affine = np.diag([-spacing[0], -spacing[1], spacing[2], 1.0])
    affine[:3, 3] = (40.0, -12.0, 300.0)
    out, masks = pair(v, affine=affine), tuple(v == c for c in (IVC, LEFT, RIGHT))
    topology = EM2.MCG.classify_topology(masks)["class26"]
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    assert (out["status"] == "apart") == (topology == "disconnected") and out["direct"] == (topology == "direct")
    assert out["gap_mm"] == pytest.approx(EM2.bridging_gap(masks[0] | masks[1] | masks[2], a, b, spacing)[0])
    article = AC.one_grid(v, {"inferior_vena_cava": IVC, "iliac_vena_left": LEFT, "iliac_vena_right": RIGHT}, affine, "right_vein")
    mirrored = pair(v, IVC, RIGHT, LEFT, affine=affine)
    assert (mirrored["status"] == "joined") == article["path"]
    if article.get("narrowing_pct") is not None and np.isfinite(article["narrowing_pct"]):
        assert mirrored["narrowing_pct"] == pytest.approx(article["narrowing_pct"], abs=1e-6)
        assert mirrored["change_mm"] == pytest.approx(article["lowest_to_label_change_mm"], abs=1e-6)


def test_the_command_reads_label_maps_and_folders_and_reports_a_mask_that_it_cannot_read(tmp_path, capsys):
    v = confluence(gap_planes=2)
    nib.save(nib.Nifti1Image(v, AFFINE), tmp_path / "map.nii.gz")
    (tmp_path / "folder").mkdir()
    for name, number in LC.LABELS.items():
        nib.save(nib.Nifti1Image((v == number).astype(np.uint8), AFFINE), tmp_path / "folder" / f"{name}.nii.gz")
    (tmp_path / "broken.nii.gz").write_bytes(b"not an image")
    code = LC.main([str(tmp_path / n) for n in ("map.nii.gz", "folder", "broken.nii.gz")] + ["--out", str(tmp_path / "report.csv")])
    rows = list(csv.DictReader(open(tmp_path / "report.csv")))
    by_mask = {name: [{k: x for k, x in r.items() if k != "mask"} for r in rows if r["mask"].endswith(name)] for name in ("map.nii.gz", "folder", "broken.nii.gz")}
    assert code == 1 and by_mask["map.nii.gz"] == by_mask["folder"] and len(by_mask["folder"]) == 21
    assert by_mask["map.nii.gz"][0]["status"] == "apart" and by_mask["map.nii.gz"][0]["gap_mm"] == "3.00" and by_mask["map.nii.gz"][5]["status"] == "absent"
    assert [r["status"] for r in by_mask["broken.nii.gz"]] == ["failed"] and "failed" in capsys.readouterr().err


def test_other_labels_and_pairs_can_be_given(tmp_path):
    v = np.zeros((10, 10, 30), np.uint8)
    v[4:6, 4:6, 5:12], v[4:6, 4:6, 13:25] = 1, 2
    nib.save(nib.Nifti1Image(v, AFFINE), tmp_path / "m.nii.gz")
    (tmp_path / "l.json").write_text(json.dumps({"lower": 1, "upper": 2}))
    (tmp_path / "p.json").write_text(json.dumps([{"first": "upper", "second": "lower"}]))
    assert LC.main([str(tmp_path / "m.nii.gz"), "--labels", str(tmp_path / "l.json"), "--pairs", str(tmp_path / "p.json"), "--out", str(tmp_path / "r.csv")]) == 0
    row, = csv.DictReader(open(tmp_path / "r.csv"))
    assert (row["status"], row["gap_mm"], row["flag"]) == ("apart", "1.50", "review")


def test_an_oblique_or_turned_grid_is_refused():
    v = confluence()
    turned = np.array([[0, 0, 1.5, 0], [0, 1.5, 0, 0], [1.5, 0, 0, 0], [0, 0, 0, 1.0]])
    sheared = AFFINE + np.array([[0, 0.3, 0, 0]] + [[0] * 4] * 3)
    for affine, message in ((turned, "along the body"), (sheared, "not orthogonal")):
        with pytest.raises(ValueError, match=message):
            pair(v, affine=affine)


def test_the_published_list_of_pairs_is_the_one_that_the_program_uses():
    published = json.loads((pathlib.Path(LC.__file__).parent / "pairs_totalsegmentator.json").read_text())
    assert published == LC.PAIRS and len(published) == 21
