"""Known-answer tests for the analyses that test the interpretation (synthetic data only)."""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FA, RM = load("further_analyses"), load("reference_measurement")
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_examination_measures import EM2, INDEX, confluence  # noqa: E402


def test_the_check_flags_a_missing_path_and_a_narrowing_at_a_label_change_only():
    path = pd.Series([False, True, True, True, True])
    narrowing, distance = pd.Series([np.nan, 80, 80, 20, np.nan]), pd.Series([None, 1.0, 9.0, 1.0, None])
    assert FA.flagged(path, narrowing, distance).tolist() == [True, True, False, False, False]


def test_area_under_curve_known_values():
    y = pd.Series([True, True, False, False])
    assert FA.area_under_curve(pd.Series([4, 3, 2, 1.0]), y) == 1
    assert FA.area_under_curve(pd.Series([1, 1, 1, 1.0]), y) == 0.5
    assert FA.area_under_curve(pd.Series([4, 1, 3, 2.0]), y) == 0.5


def test_half_of_the_area_is_29_percent_of_the_diameter():
    assert FA.AREA_HALVED == pytest.approx(29.289, abs=1e-3)
    assert (1 - FA.AREA_HALVED / 100) ** 2 == pytest.approx(0.5)


def exams(**columns):
    n = len(next(iter(columns.values())))
    base = {"cohort": ["AMOS"] * n, "case": [f"c{k}" for k in range(n)], "participant": [f"p{k}" for k in range(n)], "native_disc": [True] * n, "distinct": [True] * n,
            "ivc_core_hu": [150.0] * n, "lciv_core_hu": [140.0] * n, "ivc_core_sd": [5.0] * n, "lciv_core_sd": [5.0] * n, "vein_core_hu": [140.0] * n, "native_corridor_hu": [145.0] * n}
    return pd.DataFrame({**base, **columns})


def test_every_disconnected_examination_has_one_class_of_evidence():
    m = exams(native_corridor_hu=[145.0, 145.0, 20.0, 40.0, 60.0, 145.0], distinct=[True, True, True, False, False, True], vein_core_hu=[140.0, 140, 140, 40, 80, 140],
              native_disc=[True, True, True, True, True, False])
    amos = pd.DataFrame({"cohort": ["AMOS"], "case": ["c0"], "corridor_in_manual_ivc": [0.7]})
    e = FA.evidence(m, amos).set_index("evidence").events
    assert e.iloc[:5].tolist() == [1, 1, 1, 1, 1] and e["vein by either test"] == 2


def test_the_example_is_the_middle_of_its_group():
    n = 5
    m = exams(native_bridging_gap_mm=[9.0, 1.0, 3.0, 2.0, 50.0])
    m = m.assign(inference_disc=True, native_disc6=True, inference_disc6=True, native_interval_mm=2.5, native_class26="disconnected", inference_class26="disconnected",
                 inference_bridging_gap_mm=1.5, native_minimum_d_mm=np.nan, native_narrowing_pct=np.nan)
    t = FA.examples(m)
    assert len(m) == n and t.case.tolist() == ["c2"] and t.of.tolist() == [n]


@pytest.mark.parametrize("gap", [0.0, 15.0])
def test_a_longer_reference_cava_repairs_the_path_and_the_diameter(gap):
    """The prediction loses the top of the left iliac label; a cava label that reaches down over it gives the full diameter back."""
    whole, affine = confluence((1.5, 1.5, 1.5), 0.0, radius_left=8.0)
    cut, _ = confluence((1.5, 1.5, 1.5), gap, radius_left=8.0)
    masks = [tuple(v == INDEX[n] for n in EM2.VEINS) for v in (whole, cut)]
    lost = masks[0][1] & ~masks[1][1]
    predicted = RM.measure((masks[1][0], masks[1][1], np.zeros_like(lost)), INDEX, affine)
    repaired = RM.measure((masks[1][0] | lost, masks[1][1], np.zeros_like(lost)), INDEX, affine)
    assert predicted["path"] == (gap == 0) and repaired["path"]
    if gap:
        assert repaired["narrowing_pct"] < 25 and predicted["class26"] == "disconnected"


SR = load("second_reference")


def test_a_reference_cava_that_reaches_lower_repairs_the_measurement_in_the_swap():
    whole, affine = confluence((1.5, 1.5, 1.5), 0.0, radius_left=8.0)
    cut, _ = confluence((1.5, 1.5, 1.5), 15.0, radius_left=8.0)
    lost = (whole == INDEX["iliac_vena_left"]) & (cut == 0)
    cut[cut == INDEX["iliac_vena_right"]] = 0          # no way around the gap
    truth = (whole == INDEX["inferior_vena_cava"]) | lost
    out = SR.swap(cut, truth, INDEX, affine)
    assert not out["predicted"]["path"] and out["reference"]["path"] and out["both"]["path"]
    assert out["reference_ends_lower_mm"] > 5 and 0.5 < out["ivc_dice"] < 1
    assert SR.low_end(truth, affine) == pytest.approx(affine[2, 2] * np.argwhere(truth)[:, 2].min())


def test_the_grid_keeps_its_direction_and_loses_only_the_rounding_of_the_header():
    affine = np.array([[-1.5, 2e-4, 0, 100], [2e-4, 1.5, 0, 0], [0, 0, 5.0, 0], [0, 0, 0, 1.0]])
    assert np.diag(SR.square(affine))[:3] == pytest.approx([-1.5, 1.5, 5.0], abs=1e-6)
    turned = np.array([[1.5, 0.3, 0, 0], [-0.3, 1.5, 0, 0], [0, 0, 1.5, 0], [0, 0, 0, 1.0]])
    assert np.allclose(SR.square(turned), turned, atol=1e-12)          # already perpendicular: the rotation is kept
    rounded = turned.copy()
    rounded[:3, :3] += 1.5 * 0.0004 * np.array([[0, 1, -1], [1, 0, 1], [1, 1, 0]])
    rounded[:3, 3] = (12.0, -30.0, 400.0)
    with pytest.raises(ValueError):
        SR.EM2.GC.spacing_from_affine(rounded)
    fixed = SR.square(rounded)
    assert np.allclose(SR.EM2.GC.spacing_from_affine(fixed), SR.GV.grid_spacing(rounded))
    assert np.abs(fixed - rounded)[:3, :3].max() < 1.5 * 0.001 and np.array_equal(fixed[:3, 3], rounded[:3, 3])
    with pytest.raises(ValueError):                    # axes that are not at right angles
        SR.square(np.array([[1.5, 0.3, 0, 0], [0, 1.5, 0, 0], [0, 0, 1.5, 0], [0, 0, 0, 1.0]]))


def test_kept_label_maps_are_read_with_the_numbers_of_the_run_that_wrote_them():
    import ast
    source = ast.parse((pathlib.Path(SR.__file__).parent / "vista3d_run.py").read_text())
    prompts = next(ast.literal_eval(node.value) for node in source.body if isinstance(node, ast.Assign) and node.targets[0].id == "PROMPTS")
    assert tuple(prompts) == SR.VISTA3D_ORDER
    volume, affine = confluence((1.5, 1.5, 1.5), 0.0, radius_left=8.0)
    for variant in ("vista3d", "ct15"):
        index = SR.kept_index(variant)
        renumbered = np.zeros_like(volume)
        for name in SR.EM2.VEINS:
            renumbered[volume == INDEX[name]] = index[name]
        assert SR.both_vessels(renumbered, index, affine)["vein"]["class26"] == "direct"
    assert SR.kept_index("vista3d")["iliac_vena_left"] == 5 and SR.kept_index("ct15")["iliac_vena_left"] == SR.GV.CARDIAC.index("iliac_vena_left") + 1


def test_a_source_that_lacks_a_measurable_examination_is_refused():
    m = pd.DataFrame({"cohort": "AMOS", "case": ["a", "b"]})
    assert FA.SU.all_measured(m, m, "artery") is m
    with pytest.raises(ValueError, match="1 measurable"):
        FA.SU.all_measured(m[:1], m, "artery")
