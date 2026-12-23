"""Known-answer tests for the experiment that cuts training labels (synthetic data only)."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("label_experiment", HERE / "label_experiment.py")
LE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LE)
I = LE.INDEX
VEIN, ARTERY, GUT = "inferior_vena_cava to iliac_vena_left", "aorta to iliac_artery_left", "esophagus to stomach"


def body():
    """A vena cava and an aorta that split into two branches each, and an esophagus on a stomach; every label is joined."""
    v = np.zeros((60, 30, 60), np.uint8)
    for x, trunk, left, right in ((15, "inferior_vena_cava", "iliac_vena_left", "iliac_vena_right"), (35, "aorta", "iliac_artery_left", "iliac_artery_right")):
        v[x - 4:x + 4, 10:16, 30:58] = I[trunk]
        v[x - 7:x, 10:16, 2:30] = I[left]
        v[x:x + 7, 10:16, 2:30] = I[right]
    v[50:55, 20:25, 30:58] = I["esophagus"]
    v[46:58, 16:28, 5:30] = I["stomach"]
    return v


def opened(volume):
    m = LE.measure(volume, (1.5, 1.5, 1.5))
    return {k: not m[k]["linked"] for k in (VEIN, ARTERY, GUT)} | {"class": m["class26"]}


def test_each_cut_opens_its_own_junction_and_no_other():
    cases = {"half_vein": ["a"], "half_others": ["b"]}
    maps = LE.arm_labels(body(), "a", cases)
    assert opened(maps["intact"]) == {VEIN: False, ARTERY: False, GUT: False, "class": "direct"}
    assert opened(maps["vein"]) == {VEIN: True, ARTERY: False, GUT: False, "class": "disconnected"}
    assert opened(maps["others"]) == {VEIN: False, ARTERY: True, GUT: True, "class": "direct"}
    assert np.array_equal(maps["half"], maps["vein"]) and np.array_equal(LE.arm_labels(body(), "b", cases)["half"], maps["others"])


def test_the_cut_only_deletes_and_leaves_three_voxels():
    whole = body()
    gone = LE.cut(whole, "inferior_vena_cava", ("iliac_vena_left", "iliac_vena_right"))
    changed = gone != whole
    assert (gone[changed] == 0).all() and set(np.unique(whole[changed])) == {I["inferior_vena_cava"]}
    assert np.unique(np.argwhere(changed)[:, 2]).tolist() == [30, 31, 32]
    assert LE.measure(gone, (1.5, 1.5, 1.5))[VEIN]["gap_mm"] == pytest.approx(4.5)
    assert np.array_equal(whole, body())                       # the source is not changed


def test_the_selection_takes_joined_cases_only_and_splits_them_once(tmp_path):
    joined = {j: {"linked": True} for j in ("ivc_rciv", "aorta_iliac_artery_left", "aorta_iliac_artery_right")}
    rows = [{"case": f"s{k:03d}", "class26": "direct", "junctions": joined} for k in range(90)]
    rows += [{"case": "s900", "class26": "disconnected", "junctions": joined},
             {"case": "s901", "class26": "direct", "junctions": {**joined, "ivc_rciv": {"linked": False}}}]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "m.csv").write_text("image_id;split\n" + "\n".join(f"{r['case']};{'test' if r['case'] < 's020' else 'train'}" for r in rows))
    c = LE.select(tmp_path / "a.jsonl", tmp_path / "m.csv")
    assert len(c["held_out"]) == LE.HELD_OUT and set(f"s{k:03d}" for k in range(20)) <= set(c["held_out"])
    assert not set(c["held_out"]) & set(c["train"]) and len(c["train"]) == 40 and "s900" not in c["train"] and "s901" not in c["train"]
    assert sorted(c["half_vein"] + c["half_others"]) == c["train"] and len(c["half_vein"]) == 20
    assert c == LE.select(tmp_path / "a.jsonl", tmp_path / "m.csv")


def test_the_sample_takes_every_participant_once_and_is_fixed(tmp_path):
    import csv
    rows = [{"cohort": c, "case": f"{c}{k}_{j}", "participant": f"{c}:{k}"} for c in ("B", "A") for k in range(30) for j in range(1 + k % 3)]
    with open(tmp_path / "e.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, ["cohort", "case", "participant"])
        writer.writeheader()
        writer.writerows(rows)
    s = LE.sample(tmp_path / "e.csv", 12)
    assert sorted(r["cohort"] for r in s) == ["A"] * 12 + ["B"] * 12 and len({r["participant"] for r in s}) == 24
    assert all(r in rows for r in s) and s == LE.sample(tmp_path / "e.csv", 12)


def test_the_labels_of_totalsegmentator_are_collected_under_the_numbers_of_the_experiment(tmp_path, monkeypatch):
    import argparse
    import nibabel as nib
    folder, index = tmp_path / "A" / "a1", {name: 100 + k for name, k in I.items()}
    folder.mkdir(parents=True)
    volume = vessels()
    theirs = np.where(volume > 0, volume + 100, 7).astype(np.uint8)          # 7 is a structure that the experiment does not use
    nib.save(nib.Nifti1Image(theirs, np.diag([1.5, 1.5, 1.5, 1.0])), str(folder / "internal_multilabel.nii.gz"))
    monkeypatch.setattr(LE.EM2, "total_index", lambda where: index)
    (tmp_path / "m.json").write_text(json.dumps([{"cohort": "A", "case": "a1", "participant": "A:1"}]))
    LE.collect(argparse.Namespace(manifest=tmp_path / "m.json", grid_root=tmp_path, out=str(tmp_path / "total.jsonl")))
    (name, data), = LE.members([tmp_path / "total.predictions.tar"])
    record = LE.diameters_of((name, data))
    assert name == "A/a1/total.npz" and record["status"] == "ok" and record["arm"] == "total"
    assert record["left_vein"] == LE.diameter(volume, np.diag([1.5, 1.5, 1.5, 1.0]), LE.VESSELS["left_vein"])


def test_every_network_gets_the_plan_of_the_joined_labels(tmp_path, monkeypatch):
    import argparse
    import sys
    import types
    calls, raw, pre = [], tmp_path / "raw", tmp_path / "pre"
    for arm, number in LE.ARMS.items():
        (raw / f"Dataset{number}_{arm}").mkdir(parents=True)
        (raw / f"Dataset{number}_{arm}" / "dataset.json").write_text(json.dumps({"of": arm}))
    first = pre / "Dataset701_intact"

    def fingerprints(numbers, **_):
        first.mkdir(parents=True)
        (first / "dataset_fingerprint.json").write_text("{}")
        calls.append(("fingerprint", *numbers))

    def plans(numbers):
        (first / "nnUNetPlans.json").write_text(json.dumps({"dataset_name": first.name, "patch": 128}))
        calls.append(("plan", *numbers))

    api = types.ModuleType("nnunetv2.experiment_planning.plan_and_preprocess_api")
    api.extract_fingerprints, api.plan_experiments, api.preprocess = fingerprints, plans, lambda numbers, *_: calls.append(("preprocess", *numbers))
    for name in ("nnunetv2", "nnunetv2.experiment_planning"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, api.__name__, api)
    monkeypatch.setenv("nnUNet_raw", str(raw))
    monkeypatch.setenv("nnUNet_preprocessed", str(pre))
    LE.plan(argparse.Namespace(workers=1))
    assert calls == [("fingerprint", 701), ("plan", 701), *[("preprocess", n) for n in LE.ARMS.values()]]
    for arm, number in list(LE.ARMS.items())[1:]:
        folder = pre / f"Dataset{number}_{arm}"
        assert json.loads((folder / "nnUNetPlans.json").read_text()) == {"dataset_name": folder.name, "patch": 128}
        assert json.loads((folder / "dataset.json").read_text()) == {"of": arm} and (folder / "dataset_fingerprint.json").exists()


def test_dice_of_a_label_with_itself_and_of_an_absent_label():
    v = body()
    d = LE.dice(v, v)
    assert d["aorta"] == 1 and LE.dice(v, np.zeros_like(v))["aorta"] == 0 and LE.dice(np.zeros_like(v), np.zeros_like(v))["aorta"] is None


def test_a_rotated_grid_is_read_and_the_prediction_keeps_the_order_of_the_axes(tmp_path):
    pytest.importorskip("nnunetv2")
    import nibabel as nib
    rng = np.random.default_rng(3)
    volume = rng.integers(0, 9, (5, 6, 7)).astype(np.int16)
    angle = np.deg2rad(5)
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    affine[:2, :2] = 1.5 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    affine[0, 2] = 0.0006                                # the rounding of a header: SimpleITK refuses this grid
    nib.save(nib.Nifti1Image(volume, affine), str(tmp_path / "ct_0000.nii.gz"))

    class Copy:
        def predict_single_npy_array(self, image, properties, *_):
            assert image.shape == (1, 7, 6, 5) and properties["spacing"] == pytest.approx([1.5] * 3, abs=1e-3)
            return image[0]
    assert np.array_equal(LE.predict(Copy(), tmp_path / "ct_0000.nii.gz"), volume)


def test_a_training_that_runs_out_of_time_saves_the_epoch_and_continues_with_the_next():
    class Trainer:
        def __init__(self, start=0):
            self.current_epoch, self.num_epochs, self.save_every, self.saved = start, 10, 5, []

        def on_epoch_end(self):                      # the rule of nnU-Net
            if (self.current_epoch + 1) % self.save_every == 0 and self.current_epoch != self.num_epochs - 1:
                self.saved.append(self.current_epoch + 1)
            self.current_epoch += 1

    class Left(Exception):
        pass

    def leave(code):
        assert code == 0
        raise Left

    now = [0.0]
    first = Trainer()
    LE.stop_in_time(first, 1.0, clock=lambda: now[0], leave=leave)
    with pytest.raises(Left):
        while first.current_epoch < first.num_epochs:
            now[0] += 9                              # seconds per epoch: the minute is over in the seventh epoch
            first.on_epoch_end()
    assert first.current_epoch == 7 and first.saved == [5, 7]
    second = Trainer(start=first.saved[-1])
    LE.stop_in_time(second, 1.0, clock=lambda: now[0], leave=leave)
    while second.current_epoch < second.num_epochs:
        now[0] += 25 if second.current_epoch == 9 else 9
        second.on_epoch_end()                        # it ends by itself, also when the last epoch uses up the time
    assert second.current_epoch == 10


def vessels(narrow=None):
    """Two tubes of 6 mm radius that split into two branches; the left vein is `narrow` mm in radius for 12 mm below its start."""
    v = np.zeros((110, 40, 130), np.uint8)
    x, y = np.ogrid[:110, :40]
    for centre, trunk, left, right in ((30, "inferior_vena_cava", "iliac_vena_left", "iliac_vena_right"), (80, "aorta", "iliac_artery_left", "iliac_artery_right")):
        for z in range(10, 120):
            if z >= 75:
                v[:, :, z][np.hypot(x - centre, y - 20) <= 4.0] = I[trunk]
                continue
            for side, name in ((-1, left), (1, right)):
                r = narrow / 1.5 if narrow and name == "iliac_vena_left" and 60 <= z <= 68 else 4.0
                v[:, :, z][(np.hypot(x - centre - side * min(1 + 0.8 * (75 - z), 12), y - 20) <= r) & (v[:, :, z] == 0)] = I[name]
    return v


def test_the_diameter_finds_a_neck_in_the_vein_and_none_in_the_artery():
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    plain, neck = ({k: LE.diameter(vessels(narrow=n), affine, names) for k, names in LE.VESSELS.items()} for n in (None, 2.3))
    assert plain["left_vein"]["state"] == neck["left_vein"]["state"] == "path" and plain["left_vein"]["class26"] == "direct"
    assert plain["left_vein"]["narrowing_pct"] < 20 and neck["left_vein"]["narrowing_pct"] > 45
    assert neck["left_vein"]["minimum_d_mm"] < 7.5 and neck["left_artery"] == plain["left_artery"] and plain["left_artery"]["narrowing_pct"] < 20
    cut = LE.cut(vessels(), "inferior_vena_cava", ("iliac_vena_left", "iliac_vena_right"))
    assert LE.diameter(cut, affine, LE.VESSELS["left_vein"]) == {"state": "no path", "class26": "disconnected"}
    assert LE.diameter(cut, affine, LE.VESSELS["left_artery"])["state"] == "path"
    assert LE.diameter(np.zeros_like(cut), affine, LE.VESSELS["left_vein"]) == {"state": "nonmeasurable"}


def test_the_rounding_of_a_header_does_not_stop_the_diameter_and_a_real_skew_does():
    exact, rounded, skewed = (np.diag([1.5, 1.5, 1.5, 1.0]) for _ in range(3))
    rounded[0, 1], rounded[2, 1] = 3e-4, -2e-4          # as in the headers of s0013 and s0806 of the released dataset
    skewed[0, 1] = 0.1
    names = LE.VESSELS["left_vein"]
    assert LE.diameter(vessels(), rounded, names) == LE.diameter(vessels(), exact, names)
    with pytest.raises(ValueError, match="orthogonal|perpendicular|skew"):
        LE.diameter(vessels(), skewed, names)


def held_out(tmp_path, monkeypatch, stop_at=None):
    """The evaluation of four networks that return the labels themselves; `stop_at` breaks it off at that prediction."""
    import nibabel as nib
    folder, names = tmp_path / "held", ["s1", "s2", "s3"]
    if not folder.exists():
        folder.mkdir()
        for name in names:
            nib.save(nib.Nifti1Image(vessels(), np.diag([1.5, 1.5, 1.5, 1])), str(folder / f"{name}_ct.nii.gz"))
            nib.save(nib.Nifti1Image(vessels(), np.diag([1.5, 1.5, 1.5, 1])), str(folder / f"{name}_label.nii.gz"))
        (tmp_path / "cases.json").write_text(json.dumps({"held_out": names}))
    calls = []

    def predict(network, path):
        calls.append((network, path.name))
        if stop_at and len(calls) == stop_at:
            raise KeyboardInterrupt
        return np.asanyarray(nib.load(str(path)).dataobj)
    monkeypatch.setattr(LE, "predictors", lambda: {arm: arm for arm in LE.ARMS})
    monkeypatch.setattr(LE, "predict", predict)
    code = LE.main(["evaluate", "--cases", str(tmp_path / "cases.json"), "--held-out", str(folder), "--out", str(tmp_path / "held_out.jsonl")])
    return code, calls


def test_a_stopped_evaluation_continues_and_ends_with_the_same_files(tmp_path, monkeypatch):
    whole, broken = tmp_path / "a", tmp_path / "b"
    whole.mkdir(), broken.mkdir()
    assert held_out(whole, monkeypatch)[0] == 0
    with pytest.raises(KeyboardInterrupt):
        held_out(broken, monkeypatch, stop_at=7)                # in the second case
    assert not (broken / "held_out.jsonl").exists()
    with open(broken / "held_out.jsonl.partial", "a") as f:     # a line and a file that were being written
        f.write('{"cohort": "relea')
    with open(broken / "held_out.predictions.tar.partial", "ab") as f:
        f.write(b"\0" * 100)
    code, calls = held_out(broken, monkeypatch)
    assert code == 0 and [n for _, n in calls] == ["s2_ct.nii.gz"] * 4 + ["s3_ct.nii.gz"] * 4
    a, b = ([{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in open(d / "held_out.jsonl")] for d in (whole, broken))
    assert a == b and len(a) == 3 and a[0]["intact"]["dice"]["aorta"] == 1
    assert [m for m in LE.members([whole / "held_out.predictions.tar"])] == [m for m in LE.members([broken / "held_out.predictions.tar"])]
    assert not list(broken.glob("*.partial")) and not list(broken.glob("*.new"))


def test_an_incomplete_file_is_never_published(tmp_path, monkeypatch):
    real = LE.kept

    def shared(out, arms):
        done, stream, tar = real(out, arms)
        pathlib.Path(out + ".partial").unlink()
        pathlib.Path(out + ".partial").write_text('{"cohort": "released", "case": "s1"}\n')      # another run took the place
        return done, stream, tar
    monkeypatch.setattr(LE, "kept", shared)
    with pytest.raises(RuntimeError, match="nothing is published"):
        held_out(tmp_path, monkeypatch)
    assert not (tmp_path / "held_out.jsonl").exists()


def test_the_diameters_are_read_from_the_kept_predictions(tmp_path, monkeypatch):
    assert held_out(tmp_path, monkeypatch)[0] == 0
    assert LE.main(["diameters", "--predictions", str(tmp_path / "held_out.predictions.tar"), "--out", str(tmp_path / "d.jsonl")]) == 0
    rows = [json.loads(line) for line in open(tmp_path / "d.jsonl")]
    direct = {k: LE.diameter(vessels(), np.diag([1.5, 1.5, 1.5, 1.0]), names) for k, names in LE.VESSELS.items()}
    assert len(rows) == 12 and [r["arm"] for r in rows[:4]] == list(LE.ARMS) and all(r["status"] == "ok" for r in rows)
    assert all({k: r[k] for k in direct} == json.loads(json.dumps(direct)) for r in rows)
