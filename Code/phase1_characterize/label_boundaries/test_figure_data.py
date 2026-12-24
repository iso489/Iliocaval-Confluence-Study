"""The figures and their source data."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = pathlib.Path(__file__).resolve().parents[3] / "Results" / "phase1_characterize" / "label_boundaries"
sys.path.insert(0, str(HERE))
import figure_data as FD  # noqa: E402
import figure_new as FN  # noqa: E402
import figure_pictures as FP  # noqa: E402
import figure_style as FS  # noqa: E402
import outcomes as OC  # noqa: E402
import source_data as SD  # noqa: E402

sys.path.remove(str(HERE))


def test_a_box_or_marker_at_the_edge_is_drawn_whole():
    fig, ax = FS.plt.subplots()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    FS.box(ax, 0, 0.2, 0.4, 0.2, "x")
    FS.interval(ax, 0.5, 0.0, 0.0, 0.1, "k", "o", True)
    markers = [line for line in ax.lines if line.get_marker() == "o"]
    assert markers and not any(line.get_clip_on() for line in markers) and not ax.patches[0].get_clip_on()
    FS.plt.close(fig)


# --- pictures ------------------------------------------------------------------------------------------------------

def test_only_the_outer_faces_of_the_voxels_are_drawn():
    mask = np.zeros((4, 4, 4), bool)
    mask[1, 1, 1] = True
    corners, normals = FP.quads(mask, np.diag([1.0, 2.0, 3.0, 1.0]))
    assert corners.shape == (6, 4, 3) and np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert np.allclose(corners.reshape(-1, 3).min(0), [0.5, 1.0, 1.5]) and np.allclose(corners.reshape(-1, 3).max(0), [1.5, 3.0, 4.5])
    mask[2, 1, 1] = True                                       # a neighbor hides one face of each
    assert len(FP.quads(mask, np.eye(4))[0]) == 10
    middle = np.array([1.5, 1, 1])
    corners, normals = FP.quads(mask, np.eye(4))
    assert ((corners.mean(1) - middle) * normals).sum(1).min() > 0      # every normal points outward


def test_a_section_shows_the_voxel_that_each_point_lies_in():
    mask = np.zeros((5, 5, 5), bool)
    mask[2, 3, 1] = True
    affine = np.diag([-1.0, 1.0, 2.0, 1.0])
    points = np.array([[[-2.0, 3.0, 2.0], [-2.4, 3.4, 2.9]], [[-2.6, 3.0, 2.0], [-40.0, 3.0, 2.0]]])
    assert FP.cut(mask, affine, points).tolist() == [[True, True], [False, False]]


def test_the_lowest_slice_is_that_of_the_largest_piece():
    mask = np.zeros((6, 6, 10), bool)
    mask[1:4, 1:4, 4:9] = True
    mask[5, 5, 0] = True                                       # a stray voxel far below
    assert np.allclose(FP.caudal_end(mask, np.eye(4)), [2, 2, 4])


def test_a_histogram_that_does_not_fit_its_scale_is_refused():
    page = FS.Page(1.0)
    ax = page.ax(0.1, 0.1, 1.0, 0.5)
    FS.strip(ax, 0, [-80, -50, 0, 20, 40, 60, 80, 99], "#000000")
    with pytest.raises(ValueError, match="more than the scale"):
        FS.strip(ax, 0, [10.0] * 9 + [60.0], "#000000")


def _veins():
    """A trunk above two branches, one voxel apart; the right branch lies between the trunk and the left one."""
    m = {k: np.zeros((12, 6, 20), bool) for k in ("ivc", "right", "left")}
    m["ivc"][4:7, 2:4, 11:19] = True
    m["right"][4:7, 2:4, 1:10] = True
    m["left"][8:11, 2:4, 1:9] = True
    return m


def test_a_state_is_computed_from_the_label_map():
    m, affine = _veins(), np.eye(4)
    assert not FP.joined(m, affine) and FP.contact(m, affine) is None
    m["right"][6, 3, 10] = True                                # reaches the trunk, but not the left branch
    assert not FP.joined(m, affine) and np.allclose(FP.contact(m, affine)[2], 11)
    m["right"][7, 3, 8] = True                                 # and now the left branch as well
    assert FP.joined(m, affine) and not FP.joined(m, affine, through=())
    FP.expect("x", True, True)
    with pytest.raises(ValueError, match="disagree"):
        FP.expect("x", False, True)


def test_a_corner_is_enough_to_join():
    m = {k: np.zeros((6, 6, 6), bool) for k in ("ivc", "right", "left")}
    m["ivc"][1:3, 1:3, 3:5], m["left"][3:5, 3:5, 1:3] = True, True
    assert FP.joined(m, np.eye(4), through=()) and FP.joined(m, np.diag([-1.0, 1.0, 2.0, 1.0]))


@pytest.mark.parametrize("step", (1.0, -1.0))
def test_the_masks_are_cut_around_the_lower_end_in_both_storage_orders(step):
    m = {k: np.zeros((8, 8, 60), bool) for k in ("ivc", "right", "left")}
    m["ivc"][2:4, 2:4, 30:58], m["right"][2:4, 2:4, 2:29], m["left"][4:6, 2:4, 2:28] = True, True, True
    affine = np.eye(4)
    if step < 0:
        m, affine = {k: v[:, :, ::-1] for k, v in m.items()}, np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 59], [0, 0, 0, 1]])
    cut, moved = FP.around_the_end(m, affine, reach=5.0)
    assert np.allclose(FP.caudal_end(cut["ivc"], moved), [2.5, 2.5, 30.0]) and cut["ivc"].shape[2] == 11


@pytest.mark.parametrize("step", [-1, 1])
def test_the_level_where_two_veins_part_is_read_from_the_ct(step):
    hu, right, left = np.full((60, 40, 30), 60.0), np.zeros((60, 40, 30), bool), np.zeros((60, 40, 30), bool)
    right[14:26, 14:26], left[34:46, 14:26] = True, True
    hu[right | left] = 130.0
    hu[14:46, 14:26, 12:] = 130.0                                                          # one lumen from slice 12 upward, two below it
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    if step < 0:                                                                           # the same body, stored from top to bottom
        hu, right, left = hu[:, :, ::-1], right[:, :, ::-1], left[:, :, ::-1]
        affine[2, 2], affine[2, 3] = -2.0, 58.0
    assert FP.veins_part(hu, right, left, np.zeros_like(right), affine, 50.0, 95.0) == pytest.approx(50 - 23)
    with pytest.raises(ValueError, match="share no lumen"):
        FP.veins_part(hu, right, left, np.zeros_like(right), affine, 20.0, 95.0)


def test_the_artery_must_lie_in_front_of_the_vein():
    front, back = np.zeros((9, 9, 9), bool), np.zeros((9, 9, 9), bool)
    front[3:6, 6:8, 3:6], back[2:7, 2:4, 4:7] = True, True
    assert np.allclose(FP.crossing(front, back, np.eye(4)), [4, 4.5, 4.5])
    with pytest.raises(ValueError, match="in front"):
        FP.crossing(back, front, np.eye(4))


# --- the numbers in the charts -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def data():
    d = FD.Data.__new__(FD.Data)
    d.at = {"tables": str(RESULTS / "tables"), "cases": str(RESULTS / "cases")}
    return d


def test_every_junction_is_drawn_with_the_counts_of_the_table(data):
    drawn, table = data.panel("5a"), data.table("structures")
    assert len(drawn) == 42 and drawn.junction.nunique() == 21
    assert drawn[drawn.labels.eq("annotations")].not_joined.sum() == table[table.source.eq("annotations") & table.events.notna()].events.sum()
    left = drawn[drawn.junction.eq("Inferior vena cava - left iliac vein")].set_index("labels")
    assert np.isclose(left.pct["predictions"], 100 * left.not_joined["predictions"] / left.n["predictions"])


def test_predictions_are_split_by_the_state_of_the_annotation(data):
    d = data.panel("5c").set_index(["vessel", "annotation"])
    assert (d.prediction_not_joined <= d.n).all() and len(d) == 8
    assert d.pct["Left iliac vein, test split", "not joined"] > d.pct["Left iliac vein, test split", "joined"]


def test_every_examination_has_exactly_one_outcome():
    d = pd.DataFrame({"no_path": [False, True, False, False, False, False], "narrowing_pct": [np.nan, np.nan, np.nan, 50.1, 50.0, -20.0], "label_absent": [True, False, False, False, False, False]})
    assert FD.outcome(d).tolist() == ["Label absent", "No path", "No distal diameter", "Narrowing above 50%", "Narrowing of 50% or less", "Narrowing of 50% or less"]
    assert FD.outcome(d.drop(columns="label_absent")).tolist()[0] == "No distal diameter"
    assert set(FN.STATE) == set(FD.OUTCOMES) and set(FN.WIDTH_COLOR) == set(FD.WIDTHS)


def test_the_mixed_labels_were_cut_at_one_vessel_in_each_training_ct(data):
    d = data.panel("6a").set_index("network")
    assert d.loc["Mixed labels", ["veins_cut", "arteries_cut"]].sum() == d.training_cts.iloc[0] == d.veins_cut["Vein cut"] == d.arteries_cut["Artery cut"]
    assert d.loc["Joined labels", ["veins_cut", "arteries_cut"]].sum() == 0


def test_the_share_of_cut_training_labels_is_drawn_against_the_predictions(data):
    d = data.panel("6f")
    assert len(d) == 40 and d.junction.nunique() == 5 and (d.groupby(["junction", "network", "training"]).size() == 1).all()
    assert np.allclose(d.training_labels_pct, 100 * d.training_labels_with_a_gap / d.training_labels) and np.allclose(d.predictions_pct, 100 * d.predictions_with_a_gap / d.predictions)
    for training, name in ((1, "experiment"), (2, "experiment_repeat")):                # the predictions are those of the table of the experiment
        t = data.table(name)
        t = t[t.group.eq("held-out CTs") & t.quantity.eq("open") & t.arm.isin(["intact", "vein", "others", "half"])]
        assert len(t) == 20 and sorted(zip(t.events, t.n)) == sorted(zip(*(d[d.training.eq(training)][k] for k in ("predictions_with_a_gap", "predictions"))))
    whole = d[d.training_labels_pct.eq(100)]
    assert len(whole) == 10 and whole.predictions_pct.eq(100).all() and d[d.training_labels_pct.eq(0)].predictions_pct.max() < 3


def test_the_vessels_of_the_ct_comparison_are_the_same_in_every_row(data):
    d, t = data.panel("6g"), data.table("same_vessels")
    assert d.groupby(["vessel", "source", "training"]).size().unstack("vessel").apply(lambda c: c.nunique()).eq(1).all()      # 43 veins and 66 arteries in each
    for _, part in d.groupby("vessel"):
        assert part.groupby(["source", "training"]).apply(lambda q: tuple(sorted(zip(q.cohort, q.case))), include_groups=False).nunique() == 1
    t = t[t.width.eq("front to back")]
    names = dict(FD.NETWORKS)
    for r in t.itertuples():
        q = d[d.vessel.eq({"left_vein": "Left iliac vein", "left_artery": "Left common iliac artery"}[r.vessel]) & d.source.eq(names.get(r.source, r.source)) & d.training.eq(r.training)]
        assert (len(q), q.no_path.sum(), q.narrowing_pct.notna().sum()) == (r.n, r.no_path, r.measured)
        assert np.isnan(r.median) or np.isclose(q.narrowing_pct.median(), r.median)


def test_every_outcome_of_the_paired_changes_counts_all_examinations(data):
    d = data.panel("6c_changes")
    assert d.outcome.drop_duplicates().tolist() == ["Not joined", "No path, no diameter, or above 50%"] and d.n.eq(300).all()      # a share of narrowed vessels falls when more have no path


def test_every_network_is_drawn_for_both_outcomes_and_both_trainings(data):
    d = data.panel("6c_changes")
    assert len(d) == 24
    for _, q in d.groupby(["outcome", "vessel", "training"]):
        assert sorted(q.network) == ["Artery cut", "Mixed labels", "Vein cut"]


def test_mask_and_ct_differ_along_the_vein_as_the_results_say(data):
    """The mask stays about 2 mm narrower for 25 mm below the end of the caval label, and farther away the medians differ by at most 1 mm."""
    d = data.table("paired_profile")                                                            # the figure is compared with this table when it is drawn
    d = d[d.vessel.eq("vein") & d.group.eq("midpoint threshold") & d.quantity.eq("mask minus CT, mm, median")].set_index("position").value.sort_index()
    below, away = d.loc[5:25], d[(d.index <= -10) | (d.index >= 30)]
    assert len(below) == 5 and below.between(-3.5, -1.5).all() and np.isclose(below.median(), -2) and len(away) == 8 and away.abs().max() <= 1
    assert d.loc[0] < 3 * below.median()                                                        # the notch itself


def test_every_chart_of_the_source_data_states_its_question_and_test():
    charts = {name for name, _ in SD.CONTENTS if name.startswith("Fig.") and ", " not in name} - {"Fig. 6a"}          # 6a holds numbers of training CTs, not results
    assert [r[0] for r in SD.RESULTS] == [name for name, _ in SD.CONTENTS if name in charts] and all(len(r) == 6 and all(r) for r in SD.RESULTS)


def test_overlap_and_junction_come_from_the_same_held_out_cts(data):
    d = data.panel("dice")
    assert len(d) == 16 and (d.joined <= d.n).all() and (d.n <= d.dice_n).all()
    cut = d[(d.network.eq("Vein cut") & d.vessel.eq("Left iliac vein")) | (d.network.eq("Artery cut") & d.vessel.eq("Left common iliac artery"))]
    assert len(cut) == 4 and cut.joined.eq(0).all() and cut.dice_median.min() > 0.95          # the overlap does not show the cut


def test_the_odds_ratio_of_the_text_has_the_interval_of_the_figure(data):
    drawn = data.panel_5c()
    drawn = drawn[drawn.odds_ratio.notna()].iloc[0]                                     # the left iliac vein in the test split comes first
    printed = data.one("paired_origin", junction="left iliac vein", group="test part", quantity="odds ratio of a gap in the prediction")
    assert np.allclose([drawn.odds_ratio, drawn.or_lo, drawn.or_hi], [printed.value, printed.lo, printed.hi], rtol=1e-6)


def test_every_odds_ratio_follows_from_the_counts_beside_it(data):
    d = data.panel("5c")
    assert d.odds_ratio.notna().sum() == 4
    for _, q in d.groupby("vessel"):
        a, b = (q[q.annotation.eq(k)].iloc[0] for k in ("not joined", "joined"))
        ratio = a.prediction_not_joined * (b.n - b.prediction_not_joined) / ((a.n - a.prediction_not_joined) * b.prediction_not_joined)
        r = q[q.odds_ratio.notna()].iloc[0]
        assert np.isclose(r.odds_ratio, ratio, rtol=1e-6) and r.or_lo < ratio < r.or_hi


def test_the_contacts_add_up_to_all_examinations(data):
    d = data.panel("2g")
    assert len(d) == 16 and (d.groupby(["vessel", "grid"]).examinations.sum() == 1873).all() and np.allclose(d.groupby(["vessel", "grid"]).pct.sum(), 100)
    left = d[d.vessel.eq("Left iliac vein") & d.joined_by.eq("disconnected")].set_index("grid").examinations
    assert left["inference"] == 1095 and left["native"] == 892


def test_the_differences_on_every_criterion_come_from_the_same_vessels(data):
    d = data.panel("4g")
    assert d.groupby(["vessel", "source"]).n.nunique().eq(1).all() and d.groupby(["vessel", "source"]).size().eq(91).all()
    for _, q in d.groupby(["vessel", "source"]):
        assert (q.sort_values("narrowing_pct").share_pct.diff().dropna() <= 1e-9).all() and (q.band_lo <= q.lo + 1e-9).mean() > 0.9      # falls, and the band is wider than the intervals


def test_the_transitions_keep_every_ct(data):
    d = data.panel("5d_changes")
    assert d.groupby("vessel").cts.sum().tolist() == [543, 580] or d.groupby("vessel").cts.sum().tolist() == [580, 543]


def test_the_changes_between_networks_agree_with_the_outcomes_of_each(data):
    d, t = data.panel("6c_changes"), data.table("paired_training")
    t = t[t.training.ne("all")].assign(training=lambda x: x.training.astype(int))
    for r in d[d.outcome.eq("Not joined")].itertuples():
        arm = {"Vein cut": "vein", "Artery cut": "others", "Mixed labels": "half"}[r.network]
        level = t[t.training.eq(r.training) & t.vessel.eq("left_vein" if r.vessel == "Left iliac vein" else "left_artery") & t.quantity.eq("disconnected")].set_index("arm").pct
        assert np.isclose(level[arm] - level["intact"], r.change_points, atol=1e-6)


def test_the_expected_share_falls_with_the_length_and_no_long_gap_closes(data):
    d = data.panel("7g")
    assert np.allclose(d.expected_pct, 100 * np.maximum(0, 1 - d.gap_length_mm / 5)) and d.joined_pct.between(0, 100).all()
    assert (d.joined_pct * 16 / 100 % 1 < 1e-6).mean() > 0.9 and d[d.gap_length_mm > 9].joined_pct.max() == 0


# --- changes between the grids -------------------------------------------------------------------------------------

def _vessel(rows):
    return pd.DataFrame([{"cohort": "A", "case": str(k), "participant": str(k), "grid": g, "path": path, "reference_d_mm": 10.0, "minimum_d_mm": d,
                          "narrowing_pct": np.nan if d is None else 10.0 * (10 - d), "lowest_to_label_change_mm": 1.0 if d is not None else None}
                         for k, pair in enumerate(rows) for g, (path, d) in zip(("native", "inference"), pair)]).astype({"minimum_d_mm": float, "narrowing_pct": float})


def test_a_change_is_the_inference_grid_minus_the_native_grid():
    v = _vessel([((True, 6.0), (True, 2.0)), ((True, 7.0), (False, None)), ((True, 8.0), (True, 7.0)), ((False, None), (False, None)), ((True, 6.0), (True, 4.0))])
    d = pd.DataFrame(OC.changes({"vein": v})).set_index("quantity")
    assert (d.events["no path"], d.n["no path"], d.gained["no path"], d.lost["no path"]) == (1, 5, 1, 0)
    assert d.n["minimum_d_mm"] == 3 and d["median"]["minimum_d_mm"] == -2.0 and d["median"]["narrowing_pct"] == 20.0      # examinations with both results
    assert d.events["narrowing above 50 percent"] == 2 and d.n["narrowing above 50 percent"] == 3
    assert d.before["no path or narrowing above 50 percent"] == 20.0 and d.after["no path or narrowing above 50 percent"] == 80.0


def test_the_levels_and_the_changes_come_from_the_same_examinations(data):
    change, level = data.table("outcomes"), data.table("controls")
    level = level[level.group.eq("All")].set_index(["vessel", "grid", "quantity"])
    for r in change[change.quantity.isin(["no path", "no path or narrowing above 50 percent"])].itertuples():
        for grid, value in (("native", r.before), ("inference", r.after)):
            assert np.isclose(value, level.pct[r.vessel, grid, r.quantity])
            assert r.n == level.n[r.vessel, grid, r.quantity]


# --- source data ---------------------------------------------------------------------------------------------------

def test_the_source_data_name_an_examination_without_its_date():
    assert SD.short("PETCT_a2a68bbe97_08-21-2003-NA-PET-CTGanzkoerpernativu.mitKM-31502") == "PETCT_a2a68bbe97_31502"
    assert SD.short("amos_0236") == "amos_0236" and SD.short("s0441") == "s0441"


def test_every_sheet_with_a_test_or_an_interval_is_described():
    names = [k for k, _ in SD.CONTENTS]
    assert len(set(names)) == len(names) and max(map(len, names)) <= 31                      # the limit of the file format
    assert all(r[0] in names and len(r) == 6 and all(r) for r in SD.RESULTS)
    assert not any(c in str(SD.CONTENTS + SD.RESULTS) for c in "\u2013\u2014")
