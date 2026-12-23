"""Known-answer tests for the topology metrics, the arterial crossing, the scores at the boundary, and the label frequency."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TM, AX, PS, LF = (load(name) for name in ("topology_metrics", "arterial_crossing", "pinch_scores", "label_frequency"))
SPACING = np.array([1.5, 1.5, 1.5])


def tube(first, second, shape=(30, 30, 60)):
    volume = np.zeros(shape, np.uint8)
    volume[10:18, 10:18, 30:55] = first
    volume[10:18, 10:18, 5:30] = second
    return volume


def test_a_gap_changes_the_number_of_pieces_and_hardly_the_overlap():
    truth = tube(1, 2) * (np.hypot(*(np.indices((30, 30)) - 13)) < 3.6)[:, :, None]
    predicted = truth.copy()
    predicted[:, :, 29:31] = 0
    row = TM.tree(TM.TREES["vein"], truth, predicted, SPACING)
    assert row["joined"] == {"annotation": True, "prediction": False}
    assert row["pieces"] == {"annotation": 1, "prediction": 2} == row["large_pieces"]
    assert row["dice"] == pytest.approx(2 * 48 / (50 + 48)) and 0.9 < row["centerline_dice"] < 1 and row["surface_share"] > 0.9
    same = TM.tree(TM.TREES["vein"], truth, truth, SPACING)
    assert same["dice"] == same["centerline_dice"] == same["surface_share"] == 1


def test_specks_are_counted_apart():
    truth = tube(1, 2)
    predicted = truth.copy()
    predicted[2:4, 2:4, 40:42] = 1
    with pytest.raises(ValueError, match="skeleton of a mask is empty"):
        TM.metrics(truth > 0, truth > 0, SPACING)                   # an even block thins to nothing
    assert TM.pieces(predicted > 0) == (2, 1)
    assert TM.tree(TM.TREES["artery"], truth, predicted, SPACING) == {"state": "a label is absent"}


def crossing_case(turn=False):
    """The vein runs along z at x = 60 mm; the artery passes from x = 40 to x = 80 mm and meets it at z = 45 mm. The labels meet at z = 29.25 mm."""
    index = {"inferior_vena_cava": 1, "iliac_vena_left": 2, "iliac_vena_right": 3, "iliac_artery_right": 4}
    volume = np.zeros((70, 40, 60), np.uint8)
    volume[38:43, 10:15, 20:55], volume[38:43, 10:15, 2:20] = 1, 2
    for z in range(10, 51):
        x = 40 + (30 - z)
        volume[x - 2:x + 3, 20:25, z] = 4
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    if turn:                                                        # the first axis runs to the left of the patient
        volume, affine = volume[::-1], np.array([[-1.5, 0, 0, 69 * 1.5], [0, 1.5, 0, 0], [0, 0, 1.5, 0], [0, 0, 0, 1.0]])
    return volume, index, affine


@pytest.mark.parametrize("turn", (False, True))
def test_the_crossing_is_found_where_the_artery_passes_the_vein(turn):
    row = AX.measure(*crossing_case(turn))
    assert row["state"] == "ok" and row["class26"] == "direct"
    assert row["boundary"] == pytest.approx([60, 18, 29.25]) and row["above_mm"] == pytest.approx(15.25)
    # its front lies 11.25 mm behind the boundary, and its axis x + z = 105 mm with a half-width of 3.75 mm along x passes beside it
    assert row["artery_mm"] == pytest.approx(np.hypot(11.25, (105 - 60 - 29.25 - 3.75) / np.sqrt(2)), abs=0.5)
    assert "artery_farther_mm" not in row                            # the left label is shorter than 30 mm here


def test_the_crossing_does_not_follow_the_end_of_the_label():
    """The same vessels with the boundary moved by 15 mm: the crossing stays, so its distance to the boundary changes by as much."""
    volume, index, affine = crossing_case()
    moved = volume.copy()
    moved[38:43, 10:15, 20:30] = 2
    first, second = AX.measure(volume, index, affine), AX.measure(moved, index, affine)
    assert second["boundary"][2] - first["boundary"][2] == pytest.approx(15) and first["above_mm"] - second["above_mm"] == pytest.approx(15)


def test_the_distance_to_the_artery_is_measured_to_its_surface():
    assert AX.nearest(np.array([[10.0, 0, 0], [30.0, 0, 0]]), (0, 0, 0), (1.5, 1.5, 1.5)) == pytest.approx(9.25)
    assert AX.nearest(np.array([[0.5, 0, 0]]), (0, 0, 0), (1.5, 1.5, 1.5)) == 0


def test_an_artery_that_does_not_cross_is_not_given_a_crossing():
    volume, index, affine = crossing_case()
    left, right = volume.copy(), volume.copy()
    left[left == 4], right[right == 4] = 0, 0
    left[20:25, 20:25, 10:50], right[55:60, 20:25, 10:50] = 4, 4
    assert AX.measure(left, index, affine)["state"] == "no crossing in the scan"
    assert AX.measure(right, index, affine)["state"] == "the artery begins to the right of the boundary"
    left[left == 4] = 0
    assert AX.measure(left, index, affine)["state"] == "the artery label is absent"


def test_the_scores_are_read_where_the_annotation_has_vein_and_the_prediction_has_none():
    truth = tube(1, 2)
    predicted = truth.copy()
    predicted[:, :, 29:31] = 0
    predicted[10, 10:18, 5:12] = 0                                  # an ordinary edge, 27 mm and more from the boundary
    score = np.where(predicted > 0, 0.98, 0.0).astype(np.float32)
    score[10:18, 10:18, 29:31], score[10, 10:18, 5:12] = 0.05, 0.5
    score[10, 10, 5] = np.nan
    row = PS.measure(truth, predicted, score, SPACING)
    assert row["state"] == "ok" and not row["prediction_joined"]
    near, far = row["boundary, missed"], row["elsewhere, missed"]
    assert near["n"] == 128 and near["median"] == pytest.approx(0.05) and near["below_10"] == 1 and near["between_20_and_80"] == 0
    assert far["n"] == 55 and far["without_score"] == 1 and far["between_20_and_80"] == 1
    assert row["boundary, missed, inside"]["n"] == 72 and row["elsewhere, missed, inside"]["n"] == 0
    apart = truth.copy()
    apart[:, :, 29:31] = 0
    assert PS.measure(apart, truth, score, SPACING)["state"] == "the annotation is not joined"


def test_the_label_frequency_is_read_in_the_frame_of_the_boundary():
    """A tube of 12 mm along z. In two of three annotations the labels meet at full width; in the third, 6 mm are missing."""
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    whole = np.zeros((40, 40, 60), np.uint8)
    grid = np.hypot(*(np.indices((40, 40)) - 19.5)) * 1.5 <= 6.0
    whole[grid, 30:], whole[grid, :30] = 1, 2
    gap = whole.copy()
    gap[:, :, 28:32] = 0
    origin, axes = LF.frame(whole == 1, whole == 2, affine, SPACING)
    assert origin == pytest.approx([29.25, 29.25, 44.25], abs=0.8) and axes == pytest.approx(np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]), abs=0.05)
    mask = LF.read(whole > 0, affine, origin, axes)
    assert (LF.unpack(LF.pack(mask)) == mask).all() and LF.width(mask)[LF.ALONG] == pytest.approx(12, abs=0.8)
    codes = {name: LF.GO.VESSELS.index(name) + 1 for name in LF.TREES["vein"]}

    def labels(volume):
        out = np.zeros_like(volume)
        out[volume == 1], out[volume == 2] = codes["inferior_vena_cava"], codes["iliac_vena_left"]
        return out
    records = [{"vein": LF.tree(LF.TREES["vein"], labels(v), labels(whole), affine, SPACING), "artery": {"state": "a label is absent"}} for v in (whole, whole, gap)]
    assert [r["vein"]["joined"]["annotation"] for r in records] == [True, True, False]
    found = {(r["group"], r["source"], r["quantity"]): r["value"] for r in LF.summarize([dict(r, artery=r["vein"]) for r in records], n_boot=10)}
    assert found["all", "annotation", "labeled at the center, percent"] == pytest.approx(200 / 3, abs=0.1)
    assert found["all", "annotation", "majority region at the boundary, mm"] == pytest.approx(12, abs=0.8)
    flipped = LF.summarize([dict(r, artery=r["vein"]) for r in (records[0], records[2], records[2])], n_boot=10)
    values = {(r["group"], r["source"], r["quantity"]): r["value"] for r in flipped}
    assert values["all", "annotation", "majority region at the boundary, mm"] == 0 and values["all", "annotation", "majority region beside it, mm"] == pytest.approx(12, abs=0.8)
    assert values["all", "prediction", "median width of single masks at the boundary, mm"] == pytest.approx(12, abs=0.8)


def test_a_gap_wider_than_five_centimeters_still_has_a_frame():
    """The widest gaps must stay in the frequency map, or the worst labels would be left out of it."""
    x, y, z = np.meshgrid(*[np.arange(n) * 1.5 for n in (30, 30, 120)], indexing="ij")
    tube = (x - 21) ** 2 + (y - 21) ** 2 <= 36
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    origin, axes = LF.frame(tube & (z > 120), tube & (z < 55), affine, (1.5, 1.5, 1.5))
    assert abs(axes[0] @ np.array([0, 0, 1.0])) == pytest.approx(1, abs=0.02) and 85 < origin[2] < 90
    assert not LF.read(tube & ((z > 120) | (z < 55)), affine, origin, axes)[LF.ALONG].any()


def test_the_crossing_summary_counts_every_measurable_examination():
    """States are shares of all examinations, distances use those that have one, and a missing crossing is not a distance of zero."""
    RA = load("review_analyses")
    m = pd.DataFrame({"cohort": "AMOS", "case": list("abcd"), "participant": list("abcd"), "inference_disc": [True, True, False, False]})
    records = [{"cohort": "AMOS", "case": c, "status": "ok", "state": s, "artery_mm": d, **e} for c, s, d, e in (
        ("a", "ok", 2.0, {"above_mm": -12.0, "artery_farther_mm": 30.0}), ("b", "ok", 4.0, {"above_mm": 4.0}), ("c", "ok", 6.0, {"above_mm": -8.0, "artery_farther_mm": 20.0}), ("d", "no crossing in the scan", 8.0, {}))]
    found = {(r["group"], r["quantity"]): r for r in RA.crossing(m, records)}
    assert found["all", "state: ok"]["events"] == 3 and found["all", "state: ok"]["n"] == 4
    assert found["all", "boundary to the surface of the artery, mm"]["median"] == 5 and found["all", "crossing above the boundary, mm"]["n"] == 3
    assert found["all", "crossing above the boundary, mm"]["median"] == -8 and found["all", "within 10 mm along the body"]["events"] == 2
    assert found["disconnected", "30 mm farther down, to the surface of the artery, mm"]["n"] == 1


def test_the_ball_is_compared_where_both_vessels_are_joined():
    RA = load("review_analyses")
    m = pd.DataFrame({"cohort": "AMOS", "case": [f"c{k}" for k in range(6)], "participant": [f"p{k}" for k in range(6)],
                      "inference_cl_bottleneck_radius_mm": [1.5, 1.5, 3.0, 1.5, np.nan, np.nan], "native_cl_bottleneck_radius_mm": [1.5] * 6})
    records = [{"cohort": "AMOS", "case": f"c{k}", "inference": {} if k == 3 else {"bottleneck_radius_mm": 5.0}, "native": {"bottleneck_radius_mm": 5.0}} for k in range(6)]
    rows = pd.DataFrame(RA.passage(m, records)).set_index(["group", "quantity"])
    vein, artery = (rows.loc[(f"inference, {v}, both joined", "a ball of 5 mm passes")] for v in ("vein", "artery"))
    assert (vein.events, vein.n, artery.events, artery.n) == (1, 3, 3, 3)
    assert rows.loc[("inference, vein", "a ball of 5 mm passes")].n == 4 and rows.loc[("inference, artery", "largest ball, mm")]["median"] == 10
    more = pd.DataFrame(RA.passage(m, records + [{**records[0], "case": "without a left label"}]))
    assert more.equals(rows.reset_index()[more.columns])
    for wrong in (records[1:], records + records[:1]):
        with pytest.raises(ValueError):
            RA.passage(m, wrong)
