"""Known-answer tests for examination_measures.py and the scripts that use it (synthetic shapes only)."""
import importlib.util
import pathlib

import nibabel as nib
import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "examination_measures", HERE / "examination_measures.py")
EM2 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EM2)

INDEX = {name: k for k, name in enumerate(
    dict.fromkeys(EM2.VEINS + EM2.ATTENUATION_ORGANS + tuple(n for p in EM2.JUNCTIONS.values() for n in p)), 1)}


def tube(shape, spacing, start, stop, radius):
    """Voxels whose centre lies within `radius` of a segment (all in mm)."""
    grid = np.stack(np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, spacing)], indexing="ij"), -1)
    p, q = np.array(start, float), np.array(stop, float)
    t = np.clip(((grid - p) @ (q - p)) / ((q - p) @ (q - p)), 0, 1)
    return np.linalg.norm(grid - (p + t[..., None] * (q - p)), axis=-1) <= radius


def confluence(spacing=(1.5, 1.5, 1.5), gap=0.0, radius_left=6.0):
    """IVC above z = 60 mm, a left iliac tube below it; `gap` mm of the left tube's top is removed."""
    shape = tuple(int(round(d / s)) for d, s in zip((90, 60, 130), spacing))
    ivc = tube(shape, spacing, (45, 30, 60), (45, 30, 120), 9)
    left = tube(shape, spacing, (45, 30, 60), (72, 30, 8), radius_left) & ~ivc
    right = tube(shape, spacing, (45, 30, 60), (18, 30, 8), 6) & ~ivc & ~left
    volume = np.zeros(shape, np.uint8)
    volume[right] = INDEX["iliac_vena_right"]
    volume[left] = INDEX["iliac_vena_left"]
    volume[ivc] = INDEX["inferior_vena_cava"]
    if gap:
        z = np.arange(shape[2]) * spacing[2]
        top = z[np.argwhere(volume == INDEX["iliac_vena_left"])[:, 2]].max()
        cut = np.zeros(shape, bool)
        cut[:, :, z > top - gap] = True
        volume[cut & (volume == INDEX["iliac_vena_left"])] = 0
    return volume, np.diag([*spacing, 1.0])


def parts(volume):
    masks = tuple(volume == INDEX[n] for n in EM2.VEINS)
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    return masks, masks[0] | masks[1] | masks[2], a, b


@pytest.mark.parametrize("spacing", [(1.5, 1.5, 1.5), (0.8, 0.8, 5.0)])
def test_bridging_gap_is_zero_exactly_when_connected(spacing):
    for gap in (0.0, 12.0):
        volume, _ = confluence(spacing, gap)
        volume[volume == INDEX["iliac_vena_right"]] = 0
        masks, union, a, b = parts(volume)
        value, _ = EM2.bridging_gap(union, a, b, np.array(spacing))
        assert (value == 0) == EM2.linked(union, a, b)
        assert (value == 0) == (gap == 0)


def test_bridging_gap_uses_an_intermediate_piece():
    spacing = np.array([1.0, 1.0, 1.0])
    union = np.zeros((40, 5, 5), bool)
    union[0:5], union[25:30] = True, True
    union[12:15] = True                      # 7 mm from the first piece, 10 mm from the second
    a, b = np.zeros_like(union), np.zeros_like(union)
    a[0:5], b[25:30] = True, True
    value, pieces = EM2.bridging_gap(union, a, b, spacing)
    assert (value, pieces) == (10.0, 3)
    assert EM2.box_distance(np.argwhere(a), np.argwhere(b), spacing) == 20.0


def test_closing_joins_only_gaps_narrower_than_its_diameter():
    volume, affine = confluence()
    spacing = np.array([1.0, 1.0, 1.0])
    union = np.zeros((60, 30, 30), bool)
    union[5:25, 8:22, 8:22], union[29:50, 8:22, 8:22] = True, True     # a 4-mm slab is missing
    a, b = union.copy(), union.copy()
    a[27:], b[:27] = False, False
    vol = np.where(a, INDEX["inferior_vena_cava"], np.where(b, INDEX["iliac_vena_left"], 0)).astype(np.uint8)
    out = EM2.repair(union, a, b, vol, INDEX, spacing, None)
    assert [out[f"closing_{r:g}"]["linked"] for r in EM2.CLOSING_RADII_MM] == [False, True, True, True]
    assert [out[f"dilation_{r:g}"]["linked"] for r in EM2.DILATION_RADII_MM] == [False, True]
    assert out["closing_3"]["added_voxels"] <= 4 * 14 * 14
    vol[25:29, 8:22, 8:22] = INDEX["aorta"]
    assert EM2.repair(union, a, b, vol, INDEX, spacing, None)["closing_3"]["added_other_label"] == 1.0


@pytest.mark.parametrize("spacing", [(1.5, 1.5, 1.5), (0.8, 0.8, 3.0), (0.8, 0.8, 5.0)])
def test_diameters_of_a_known_vessel(spacing):
    volume, affine = confluence(spacing)
    _, union, a, b = parts(volume)
    route, path = EM2.centerline(union, a, b, volume, INDEX, affine, np.array(spacing))
    assert route["path"]
    profile = EM2.diameter_profile(path, union, volume, INDEX, affine)
    d, label = np.array(profile["d_mm"]), np.array(profile["label"])
    z = np.array(profile["z"])
    left = d[(label == 2) & (z < 35) & (z > 20)]
    cava = d[(label == 1) & (z > 80) & (z < 95)]
    assert abs(np.median(left) - 12) < 1.0
    assert abs(np.median(cava) - 18) < 1.0


def test_a_narrow_neck_is_seen_as_narrow():
    volume, affine = confluence()
    left = volume == INDEX["iliac_vena_left"]
    z = np.arange(volume.shape[2]) * 1.5
    x = np.arange(volume.shape[0]) * 1.5
    y = np.arange(volume.shape[1]) * 1.5
    keep = tube(volume.shape, (1.5,) * 3, (45, 30, 60), (72, 30, 8), 2.0)
    band = (z > 30) & (z < 42)
    pinched = volume.copy()
    pinched[left & ~keep & band[None, None, :]] = 0
    _, union, a, b = parts(pinched)
    route, path = EM2.centerline(union, a, b, pinched, INDEX, affine, np.array([1.5] * 3))
    profile = EM2.diameter_profile(path, union, pinched, INDEX, affine)
    d, zz = np.array(profile["d_mm"]), np.array(profile["z"])
    assert d[(zz > 32) & (zz < 40)].min() < 6 < 11 < np.median(d[(zz > 12) & (zz < 25)])
    del x, y


def test_no_path_is_reported_as_a_failure():
    volume, affine = confluence(gap=12.0)
    volume[volume == INDEX["iliac_vena_right"]] = 0
    _, union, a, b = parts(volume)
    route, path = EM2.centerline(union, a, b, volume, INDEX, affine, np.array([1.5] * 3))
    assert route["path"] is False and path is None


def test_a_mediated_route_runs_through_the_right_label():
    volume, affine = confluence()
    left = volume == INDEX["iliac_vena_left"]
    z = np.arange(volume.shape[2]) * 1.5
    moved = volume.copy()
    moved[left & (z > 40)[None, None, :]] = INDEX["iliac_vena_right"]
    masks, union, a, b = parts(moved)
    assert EM2.MCG.classify_topology(masks)["class26"] == "right_iliac_mediated"
    route, _ = EM2.centerline(union, a, b, moved, INDEX, affine, np.array([1.5] * 3))
    assert route["mm_in_rciv"] > 5


def test_ct_values_are_read_at_physical_points(tmp_path):
    shape = (20, 22, 24)
    data = np.fromfunction(lambda i, j, k: 2 * i + 3 * j + 5 * k, shape).astype(np.float32)
    affine = np.array([[-0.8, 0, 0, 30], [0, 0.8, 0, -12], [0, 0, 3.0, 100], [0, 0, 0, 1.0]])
    path = tmp_path / "ct.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), path)
    ct = EM2.CT(path)
    ijk = np.array([[3, 4, 5], [10.5, 7.25, 9.5]])
    points = ijk @ affine[:3, :3].T + affine[:3, 3]
    assert np.allclose(ct.at(points), 2 * ijk[:, 0] + 3 * ijk[:, 1] + 5 * ijk[:, 2], atol=1e-3)
    assert np.isnan(ct.at(np.array([[1e4, 0, 0]])))[0]


def test_corridor_attenuation_reads_the_gap_and_not_the_labels(tmp_path):
    volume, affine = confluence(gap=9.0)
    volume[volume == INDEX["iliac_vena_right"]] = 0
    values = np.full(volume.shape, -90, np.float32)
    values[tube(volume.shape, (1.5,) * 3, (45, 30, 60), (72, 30, 8), 6)] = 150   # lumen is there on the CT
    values[volume > 0] = 150
    path = tmp_path / "ct.nii.gz"
    nib.save(nib.Nifti1Image(values, affine), path)
    ct = EM2.CT(path)
    _, _, a, b = parts(volume)
    pairs = EM2.GC.closest_pairs(a, b, np.array([1.5] * 3))
    out = EM2.corridor_attenuation(pairs["minimizers"], a, b, volume, INDEX, ct, affine, np.array([1.5] * 3))
    assert np.median(out["hu_all"]) > 100
    assert np.median(np.concatenate(out["hu_controls"][2:])) < -50     # moved anterior and posterior


def test_crop_keeps_physical_positions():
    volume, affine = confluence()
    affine = affine.copy()
    affine[:3, 3] = (7, -5, 30)
    union = volume > 0
    box = EM2.bbox(union, (1.5,) * 3, 5.0)
    full = EM2.world(np.argwhere(union), affine)
    part = EM2.world(np.argwhere(union[box]), EM2.crop_affine(affine, box))
    assert np.allclose(np.sort(full, 0), np.sort(part, 0))


def test_known_truth_is_recovered_without_a_cut_and_missed_after_a_wide_one():
    volume, affine = confluence()
    volume[volume == INDEX["iliac_vena_right"]] = 0
    _, union, a, b = parts(volume)
    spacing = np.array([1.5] * 3)
    _, path = EM2.centerline(union, a, b, volume, INDEX, affine, spacing)
    out = EM2.known_truth(a, b, volume, INDEX, affine, spacing, path)
    assert out["eligible"]
    rows = out["records"]
    clean = [r for r in rows if r["cut_mm"] == 0 and r["repair"] == "none"][0]
    assert not clean["missed"] and abs(clean["error_mm"]) < 0.3 and 10 < clean["true_mm"] < 15
    wide = [r for r in rows if r["cut_mm"] == 9.0]
    assert all(r["opened"] for r in wide)
    assert [r["missed"] for r in wide if r["repair"] == "none"] == [True]
    assert [r["missed"] for r in wide if r["repair"] == "closing_1.5mm"] == [True]
    narrow = [r for r in rows if r["cut_mm"] == 3.0 and r["repair"] == "closing_3mm"][0]
    assert not narrow["missed"] and narrow["error_mm"] < 0.2


def test_levels_follow_the_affine():
    volume = np.zeros((4, 4, 10), np.uint8)
    index = {name: k for k, name in enumerate(EM2.LEVELS, 1)}
    volume[1, 1, 4:7] = index["vertebrae_L5"]
    affine = np.diag([1, 1, 5.0, 1.0])
    affine[2, 3] = -100
    out = EM2.levels(volume, index, affine)
    assert list(out) == ["vertebrae_L5"]
    assert (out["vertebrae_L5"]["zmin"], out["vertebrae_L5"]["zmax"], out["vertebrae_L5"]["z"]) == (-80.0, -70.0, -75.0)


GSPEC = importlib.util.spec_from_file_location(
    "gpu_variants", HERE / "gpu_variants.py")
GV = importlib.util.module_from_spec(GSPEC)
GSPEC.loader.exec_module(GV)


def test_through_plane_resampling_matches_scipy_and_keeps_positions():
    from scipy import ndimage as ndi
    rng = np.random.default_rng(3)
    data = np.round(ndi.gaussian_filter(rng.normal(0, 400, (12, 11, 20)), 1.0)).astype(np.int16)
    affine = np.diag([0.8, 0.8, 5.0, 1.0])
    affine[:3, 3] = (3, -4, 50)
    out = GV.resample_through_plane(nib.Nifti1Image(data, affine))
    z = np.arange(out.shape[2]) * 1.5 / 5.0
    i, j, k = np.meshgrid(np.arange(12), np.arange(11), z, indexing="ij")
    expected = ndi.map_coordinates(data.astype(np.float32), [i, j, k], order=3, mode="mirror")
    assert np.abs(np.asarray(out.dataobj) - np.clip(expected, data.min(), data.max())).max() <= 1.0
    assert np.allclose(out.affine[:3, 3], affine[:3, 3]) and np.isclose(out.affine[2, 2], 1.5)
    with pytest.raises(ValueError):
        GV.resample_through_plane(nib.Nifti1Image(data, np.diag([0.8, 0.8, 1.5, 1.0])))


def test_an_empty_run_record_is_read_from_its_attempts(tmp_path):
    import json
    line = json.dumps({"status": "mismatch", "native_topology": {"class26": "direct"}})
    (tmp_path / "qc.json").write_text("")
    (tmp_path / "attempts.jsonl").write_text('{"status": "failed"}\n' + line + "\n")
    assert EM2.recorded_run(tmp_path)["native_topology"]["class26"] == "direct"
    (tmp_path / "qc.json").write_text('{"status": "failed"}')
    with pytest.raises(ValueError):
        EM2.recorded_run(tmp_path)


RSPEC = importlib.util.spec_from_file_location(
    "reference_checks", HERE / "reference_checks.py")
RC = importlib.util.module_from_spec(RSPEC)
RSPEC.loader.exec_module(RC)


def test_pelvic_bone_is_told_from_a_vertebra():
    spacing = np.array([2.0, 2.0, 5.0])
    ct = np.full((180, 120, 12), -1000, np.float32)
    ct[10:170, 20:100] = 40                       # body, 320 mm wide
    ct[70:110, 70:90] = 400                       # a vertebra, 80 mm wide with its processes
    assert RC.bone_reach(ct, spacing)["planes_with_pelvic_bone"] == 0
    ct[40:50, 40:80, :4] = 400                    # iliac wings, about 80 to 100 mm from the midline
    ct[130:140, 40:80, :4] = 400
    out = RC.bone_reach(ct, spacing)
    assert (out["planes_with_pelvic_bone"], out["pelvic_bone_in_lowest_15mm"], out["mm_of_pelvic_bone"]) == (4, 3, 20.0)


@pytest.mark.parametrize("step,expected", [(5.0, 15.0), (-5.0, 10.0)])
def test_distance_to_the_scan_end_for_both_storage_orders(step, expected):
    mask = np.zeros((4, 4, 10), bool)
    mask[1:3, 1:3, 3:8] = True
    assert RC.above_scan_end(mask, np.diag([1.0, 1.0, step, 1.0])) == expected
    assert RC.above_scan_end(np.zeros_like(mask), np.eye(4)) is None


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_arterial_control_on_a_straight_tube_and_on_a_tube_with_a_neck():
    AC = _load("arterial_control")
    x, y, z = np.meshgrid(np.arange(40), np.arange(40), np.arange(140), indexing="ij")
    tube = (x - 20) ** 2 + (y - 20) ** 2 <= 36
    volume = np.where(tube, np.where(z >= 90, 1, 2), 0).astype(np.uint8)
    index = {"aorta": 1, "iliac_artery_left": 2, "iliac_artery_right": 3}
    plain = AC.one_grid(volume, index, np.eye(4))
    assert plain["path"] and abs(plain["narrowing_pct"]) < 3 and abs(plain["reference_d_mm"] - 12) < 0.5
    volume[(np.abs(z - 90) <= 3) & ((x - 20) ** 2 + (y - 20) ** 2 > 9)] = 0
    neck = AC.one_grid(volume, index, np.eye(4))
    assert neck["narrowing_pct"] == pytest.approx(50, abs=6) and neck["minimum_to_label_change_mm"] <= 4
    assert abs(neck["narrowing_beyond_pct"]) < 3
    veins = {"inferior_vena_cava": 1, "iliac_vena_right": 2, "iliac_vena_left": 3}
    assert AC.one_grid(volume, veins, np.eye(4), "right_vein")["narrowing_pct"] == pytest.approx(neck["narrowing_pct"])
