"""The scripts that turn measurements into the tables."""
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent


@pytest.fixture(scope="module", autouse=True)
def _path():
    sys.path.insert(0, str(HERE))
    yield
    sys.path.remove(str(HERE))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"boundaries_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(HERE))
    return module


BT, VA, AC, AN, SU, OF, OC = (_load(n) for n in ("build_tables", "variants", "acquisition_table", "analyse", "supporting", "overlap_fingerprints", "overlap_compare"))


# --- the profile across the junction ---------------------------------------------------------------------------------

def _profile(labels, diameters):
    return {"path": True, "profile": {"s_mm": list(range(len(labels))), "d_mm": diameters, "label": labels}}


def test_narrowing_reads_the_neck_against_the_vein_beyond_it():
    labels = [1] * 40 + [2] * 80
    d = [18.0] * 40 + [12.0] * 80
    d[41] = 3.0
    out = BT.narrowing(_profile(labels, d))
    assert out["reference_d_mm"] == 12.0 and out["minimum_d_mm"] == 3.0
    assert out["narrowing_pct"] == pytest.approx(75.0)
    assert out["narrowing_beyond_pct"] == pytest.approx(0.0)
    assert out["minimum_to_label_change_mm"] == pytest.approx(1.5)


def test_narrowing_has_no_reference_when_the_label_ends_too_soon():
    for beyond, known in ((29, False), (31, True)):              # 10 mm of label are needed beyond 20 mm
        out = BT.narrowing(_profile([1] * 40 + [2] * beyond, [15.0] * (40 + beyond)))
        assert np.isfinite(out["reference_d_mm"]) == known
        assert out["minimum_d_mm"] == 15.0
    assert BT.narrowing({"path": False}) == {}


def test_a_repeated_examination_replaces_only_a_failed_attempt(tmp_path):
    rows = [{"cohort": "A", "case": "1", "status": "failed"}, {"cohort": "A", "case": "2", "status": "ok", "v": 1}]
    (tmp_path / "part_00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rows = [{"cohort": "A", "case": "1", "status": "ok", "v": 3}, {"cohort": "A", "case": "2", "status": "failed"}]
    (tmp_path / "part_01.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert {r["case"]: (r["status"], r["v"]) for r in BT.read(tmp_path)} == {"1": ("ok", 3), "2": ("ok", 1)}


# --- the comparison with other runs ------------------------------------------------------------------------------------

def _runs(standard, other):
    """Examinations with the given class in the standard run and in the other run, on both grids."""
    n = len(standard)
    gap = lambda c: 5.0 if c == "disconnected" else 0.0  # noqa: E731
    full = pd.DataFrame({"cohort": ["AMOS"] * n, "case": [f"c{i}" for i in range(n)], "participant": [f"p{i}" for i in range(n)],
                         "native_class26": standard, "inference_class26": standard, "adequate": [i % 2 == 0 for i in range(n)],
                         "native_interval_mm": [1.5 if i < 10 else 5.0 for i in range(n)]})
    for g in ("native", "inference"):
        full[f"{g}_disc"] = full.native_class26.eq("disconnected")
        full[f"{g}_bridging_gap_mm"] = full.native_class26.map(gap)
        for junction in ("aorta_iliac_artery_left", "ivc_rciv"):
            full[f"{g}_{junction}_linked"] = True
            full[f"{g}_{junction}_complete"] = [i != 5 for i in range(n)]
    grid = lambda c: {"class26": c, "bridging_gap_mm": gap(c), "spacing": [1.5, 1.5, 1.5], "voxels": {"iliac_vena_left": 5},  # noqa: E731
                      "junctions": {"aorta_iliac_artery_left": {"linked": True}, "ivc_rciv": {"linked": c != "disconnected"}}}
    v = VA.table([{"cohort": "AMOS", "case": f"c{i}", "input_grid": grid(c), "inference": grid(c)} for i, c in enumerate(other)])
    return full, v


def test_runs_are_compared_within_the_same_examinations():
    d, j, x = "disconnected", "direct", "nonmeasurable"
    #        lost  opened      joined    both open        both joined     gained
    old = [d] * 1 + [j] * 3 + [d] * 9 + [d] * 7 + [j] * 11 + [x] * 2
    new = [x] * 1 + [d] * 3 + [j] * 9 + [d] * 7 + [j] * 11 + [j] * 2
    rows = pd.DataFrame(VA.compare("fast", *reversed(_runs(old, new))))
    k = rows[(rows.grid == "native") & (rows.subset == "All")].set_index("measure")
    assert set(k.label_lost.dropna()) == {1} and set(k.label_gained.dropna()) == {2}
    assert k.loc["disconnected, standard", ["events", "n"]].tolist() == [16, 30]
    assert k.loc["disconnected, this run", ["events", "n"]].tolist() == [10, 30]
    assert k.loc["disconnected, this run minus standard", "pct"] == pytest.approx(-20.0)
    assert k.loc["disconnected in both runs", "events"] == 7
    fine = rows[(rows.grid == "native") & (rows.subset == "interval <=1.5 mm")].set_index("measure")
    assert fine.loc["disconnected, standard", ["events", "n"]].tolist() == [6, 9]      # the first ten examinations, one of which lost its label
    assert fine.loc["disconnected, this run", ["events", "n"]].tolist() == [3, 9]
    assert k.loc["same class as the standard run", ["events", "n"]].tolist() == [18, 30]
    assert k.loc["gap (mm) when disconnected, this run", ["n", "median"]].tolist() == [10, 5.0]
    # Of the 31 with both labels in the standard run, one junction (the sixth examination, joined in both) touches the edge.
    assert k.loc["open, IVC to right iliac vein, this run", ["events", "n"]].tolist() == [10, 30]
    assert k.loc["open, IVC to right iliac vein, standard", ["events", "n"]].tolist() == [0, 30]
    assert k.loc["open, IVC to right iliac vein, this run minus standard", "events"] == 10


def test_an_examination_outside_the_standard_run_is_refused():
    full, v = _runs(["direct"] * 4, ["direct"] * 4)
    with pytest.raises(SystemExit):
        VA.compare("fast", v, full.iloc[:3])


def test_a_failed_examination_in_a_run_is_refused(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps({"cohort": "A", "case": "1", "status": "failed"}) + "\n")
    with pytest.raises(SystemExit):
        VA.read(tmp_path)


# --- recorded acquisition ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [("063Y", 63.0), ("006M", np.nan), ("nan", np.nan), ("100Y", 100.0), ("", np.nan)])
def test_ages_are_read_only_in_years(text, expected):
    assert AC.years(text) == expected or (np.isnan(expected) and np.isnan(AC.years(text)))


def test_an_impossible_header_age_counts_as_not_recorded():
    assert np.isnan(AC.header_age("003Y")) and AC.header_age("019Y") == 19.0


def test_examinations_without_an_export_are_counted_by_cohort():
    grid = lambda c: {"class26": c, "bridging_gap_mm": 1.0, "spacing": [1, 1, 5], "voxels": {}, "junctions": {}}  # noqa: E731
    records = [{"cohort": co, "case": str(i), "input_grid": grid(a), "inference": grid(b)}
               for i, (co, a, b) in enumerate([("AMOS", "direct", "disconnected"), ("AMOS", "disconnected", "disconnected"), ("SAROS", "nonmeasurable", "nonmeasurable")])]
    full = pd.DataFrame({"native_class26": ["direct", "disconnected", "nonmeasurable"], "inference_class26": ["disconnected"] * 2 + ["nonmeasurable"]})
    cases, summary = VA.unprocessed(records, full)
    k = summary.set_index(["group", "grid"])
    assert len(cases) == 3
    assert k.loc[("All", "native"), ["examinations", "events", "n"]].tolist() == [3, 1, 2]
    assert k.loc[("AMOS", "inference"), ["examinations", "events", "n"]].tolist() == [2, 2, 2]
    assert k.loc[("SAROS", "native"), ["examinations", "events", "n"]].tolist() == [1, 0, 0]
    assert k.loc[("added to the main analysis", "native"), ["examinations", "events", "n", "pct"]].tolist() == [6, 2, 4, 50.0]
    assert k.loc[("added to the main analysis", "inference"), ["events", "n"]].tolist() == [4, 4]


def cut_rows(**change):
    row = {"cohort": "AMOS", "case": "1", "participant": "AMOS:1", "cut_mm": 3.0, "opened": True, "repair": "none", "phase": 0,
           "true_mm": 9.0, "missed": False, "error_mm": 0.0, "minimum_mm": 8.0, "true_minimum_mm": 8.0}
    return {**row, **change}


def score(**change):
    m = pd.DataFrame({"cohort": ["AMOS"], "case": ["1"], "inference_reference_d_mm": [14.0]})
    t = AN.known_truth(pd.DataFrame([cut_rows(**change)]), m)
    return t[t.subset.eq("all")].iloc[0][["no_path_pct", "wrong_pct", "usable_pct"]].tolist()


def test_a_usable_measurement_needs_a_path_a_small_error_and_the_same_side_of_half_the_reference():
    assert score() == [0, 0, 100]
    assert score(minimum_mm=6.5) == [0, 100, 0]           # an error of 1.5 mm that crosses 7 mm, half of the reference
    assert score(minimum_mm=7.2) == [0, 0, 100]
    assert score(minimum_mm=10.0) == [0, 100, 0]          # an error of 2 mm on the same side
    assert score(missed=True, minimum_mm=np.nan) == [100, 0, 0]
    assert score(error_mm=5.0) == [0, 0, 100]             # the median diameter at the cut does not enter


def test_gaps_that_equal_a_threshold_are_counted_by_one_of_the_two_rules_only():
    m = pd.DataFrame({"cohort": "AMOS", "case": list("abcd"), "participant": list("abcd"), "native_interval_mm": 1.0, "adequate": True,
                      "native_bridging_gap_mm": [0, 2.0, 3.0, 5.0], "inference_bridging_gap_mm": [0, 3.0, 3.0, 6.0]})
    for g in AN.GRIDS:
        m[f"{g}_dominant_gap_mm"] = m[f"{g}_bridging_gap_mm"]
    t = AN.gaps(m)
    t = t[t.subset.eq("All") & t.measure.eq("bridging gap")]
    events = lambda rule, grid: int(t[t[rule].eq(3) & t.grid.eq(grid)].events.iloc[0])  # noqa: E731
    assert [events("above_mm", g) for g in AN.GRIDS] == [1, 1]
    assert [events("at_least_mm", g) for g in AN.GRIDS] == [2, 3]


def test_the_sampling_experiment_joins_two_labels_when_the_gap_plane_is_skipped():
    import sampling_experiment as SE
    ivc, left, right = (np.zeros((3, 3, 30), bool) for _ in range(3))
    ivc[:, :, 16:], left[:, :, :15] = True, True                 # one empty plane at 15
    rows = pd.DataFrame(SE.sample([ivc, left, right], 1.0))
    assert set(rows.baseline_class26) == {"disconnected"} and len(rows) == 12
    five = rows[rows.target_spacing_mm.eq(5)].set_index("phase_fraction").fixed_class26
    assert five[0.0] == "disconnected" and five[0.5] == "direct"


def test_the_model_of_disconnection_recovers_known_odds_ratios_and_leaves_out_unknown_values():
    rng = np.random.default_rng(5)
    n = 6000
    acquisition = pd.DataFrame({"cohort": rng.choice(["AMOS", "SAROS", "autoPET"], n), "case": [str(i) for i in range(n)], "sex": rng.choice(["F", "M"], n),
                                "age": rng.uniform(30, 80, n), "interval_mm": rng.uniform(1, 5, n)})
    hu = rng.normal(130, 30, n)
    logit = -0.2 + np.log(2) * acquisition.sex.eq("F") + np.log(0.8) * (acquisition.age - 55) / 10 + np.log(0.7) * (hu - 130) / 20
    m = acquisition[["cohort", "case"]].assign(participant=acquisition.case, vein_core_hu=hu)
    for g in AN.GRIDS:
        m[f"{g}_disc"] = rng.random(n) < 1 / (1 + np.exp(-logit))
    acquisition.loc[:9, "age"] = np.nan
    acquisition.loc[10:19, "sex"] = "O"
    t = SU.characteristics(m, acquisition)
    t = t[t.grid.eq("native") & t.quantity.eq("odds ratio")].set_index("group")
    assert set(t.n) == {n - 20}
    for name, truth in (("female", 2), ("age, per 10 years", 0.8), ("attenuation, per 20 HU", 0.7), ("slice interval, per mm", 1)):
        # Four 95% intervals miss at least once in about a fifth of all samples, so the bound is four standard errors.
        se = np.log(t.loc[name, "or_hi"] / t.loc[name, "or_lo"]) / (2 * 1.96)
        assert abs(np.log(t.loc[name, "odds_ratio"] / truth)) < 4 * se < 0.4, name


def test_a_fingerprint_gives_the_volume_of_whole_structures_only():
    names = list(OF.STRUCTURES)[:3]
    index = {name: i + 1 for i, name in enumerate(OF.STRUCTURES)}
    volume = np.zeros((20, 20, 20), np.uint8)
    volume[5:10, 5:10, 5:10] = index[names[0]]                    # 125 voxels of 2 x 2 x 3 mm
    volume[12:16, 5:10, 0:4] = index[names[1]]                    # touches the edge of the scan
    f = OF.fingerprint(volume, np.diag([-2.0, 2.0, 3.0, 1.0]), index)
    assert f[names[0]] == pytest.approx(1.5) and np.isnan(f[names[1]]) and np.isnan(f[names[2]])


def test_a_shared_examination_must_be_close_on_both_measures_and_a_repeat_is_not_another_participant():
    n = np.nan
    same = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], bool)          # one person scanned twice, two others
    everything = np.array([[n, .02, .01, .5], [.02, n, .5, .5], [.01, .5, n, .5], [.5, .5, .5, n]])
    bones = np.array([[n, .01, .01, .5], [.01, n, .5, .5], [.01, .5, n, .5], [.5, .5, .5, n]])
    across = [np.array([[.01, .5], [.5, .5], [.5, .01], [n, n]]), np.array([[.5, .5], [.5, .5], [.5, .01], [n, n]])]
    cuts, released, counts = OC.candidates(across, [everything, bones], same)
    assert cuts == [.02, .01] and np.argwhere(released).tolist() == [[2, 1]]                 # the first is close on one measure only
    assert counts == {"released case": (1, 4), "another participant": (2, 4), "the same participant": (2, 2)}


def test_the_repeat_is_compared_with_the_standard_run_by_label_name():
    import repeat_difference as RD
    index = {"inferior_vena_cava": 63, "iliac_vena_left": 67, "iliac_vena_right": 68, "iliopsoas_left": 88, "iliopsoas_right": 89}
    recorded, new = np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 4), np.uint8)
    recorded[0], new[0] = 67, RD.CARDIAC.index("iliac_vena_left") + 1
    recorded[1, :2], new[1] = 88, RD.CARDIAC.index("iliac_vena_left") + 1                     # 8 voxels of muscle, 8 of background
    recorded[2, 0] = 67
    row = pd.DataFrame(RD.compare(new, recorded, index)).set_index("structure").loc["iliac_vena_left"]
    assert row.to_dict() == {"repeat": 32, "standard": 20, "only_repeat": 16, "only_standard": 4, "only_repeat_in_iliopsoas": 8}


def test_rounding_of_the_axes_is_accepted_and_a_real_skew_is_refused():
    import gpu_variants as GV
    skewed = lambda cosine: np.array([[1.5, 1.5 * cosine, 0, 7], [0, 1.5 * (1 - cosine ** 2) ** .5, 0, 7], [0, 0, 1.5, 7], [0, 0, 0, 1]])  # noqa: E731
    assert GV.grid_spacing(skewed(0.0005)) == pytest.approx([1.5, 1.5, 1.5])
    for cosine in (0.0011, 0.1):
        with pytest.raises(ValueError, match="not orthogonal"):
            GV.grid_spacing(skewed(cosine))
    with pytest.raises(ValueError):
        GV.grid_spacing(np.diag([1.5, 0.0, 1.5, 1.0]))


def test_voxels_of_the_repeat_are_summed_over_examinations_and_both_iliac_veins(tmp_path):
    rows = [(c, s, 100, 90, 10 * k, k, 8 * k) for k, c in enumerate("ab", 1) for s in ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right")]
    pd.DataFrame(rows, columns=["case", "structure", "repeat", "standard", "only_repeat", "only_standard", "only_repeat_in_iliopsoas"]).to_csv(tmp_path / "r.csv", index=False)
    t = VA.repeat_voxels(tmp_path / "r.csv").set_index(["structure", "quantity"])
    both = t.loc["both iliac veins"]
    assert both.loc["only in the repeat, iliopsoas in the standard run", ["events", "n"]].tolist() == [48, 60]
    assert both.loc["only in the repeat", "pct"] == pytest.approx(15) and both.loc["only in the standard run", ["events", "n"]].tolist() == [6, 360]
    assert t.loc[("inferior_vena_cava", "only in the repeat"), "only_standard_max"] == 2


def test_the_measurements_of_a_vessel_can_be_a_file_or_a_folder_and_must_not_be_empty(tmp_path):
    m = pd.DataFrame({"cohort": "AMOS", "case": ["a", "b"], "participant": ["p", "q"], "adequate": True,
                      **{f"{g}_{c}": [1.0, 2.0] for g in AN.GRIDS for c in ("reference_d_mm", "minimum_d_mm", "narrowing_pct", "lowest_to_label_change_mm")}, **{f"{g}_disc": [False, False] for g in AN.GRIDS}})
    one = {"status": "measured", "path": True, "reference_d_mm": 9.0, "minimum_d_mm": 8.0, "narrowing_pct": 11.0}
    file, empty = tmp_path / "records" / "vessel.jsonl", tmp_path / "empty"
    file.parent.mkdir()
    empty.mkdir()
    file.write_text("".join(json.dumps({"cohort": "AMOS", "case": c, "participant": p, "status": "ok", **{g: one for g in AN.GRIDS}}) + "\n" for c, p in (("a", "p"), ("b", "q"))))
    from_file, from_folder = (SU.vessel_frames(m, {"artery": str(x)})["artery"] for x in (file, file.parent))
    assert len(from_file) == 4 and from_file.equals(from_folder)
    assert set(SU.vessel_frames(m, {"artery": None})) == {"left iliac vein"}                    # not asked for
    with pytest.raises(ValueError, match="no measurements"):
        SU.vessel_frames(m, {"artery": str(empty)})
    with pytest.raises(FileNotFoundError):
        SU.vessel_frames(m, {"artery": str(tmp_path / "absent.jsonl")})
