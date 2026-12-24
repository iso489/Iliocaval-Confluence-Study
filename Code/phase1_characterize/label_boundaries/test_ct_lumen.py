"""Known-answer tests for the width of a vessel on the CT (synthetic data only)."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ct_lumen", HERE / "ct_lumen.py")
CL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CL)
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_examination_measures import confluence  # noqa: E402

VEINS = CL.EM2.VEINS
INDEX = {n: k for k, n in enumerate(tuple(VEINS) + tuple(CL.VESSELS["artery"]) + ("vertebrae_L5",), 1)}


def scene(vein_hu=150.0, trim=0):
    """A venous confluence on a CT with muscle around it; the mask loses `trim` voxels at its wall below the top of the left label."""
    volume, affine = confluence((1.0, 1.0, 1.0), 0.0, radius_left=8.0)
    names = [importlib.import_module("test_examination_measures").INDEX[n] for n in VEINS]
    whole = np.zeros_like(volume)
    for name, code in zip(VEINS, names):
        whole[volume == code] = INDEX[name]
    ct = ndi.gaussian_filter(np.where(whole > 0, vein_hu, 60.0).astype(np.float32), 0.6)
    mask = whole.copy()
    if trim:
        left = whole == INDEX["iliac_vena_left"]
        top = np.argwhere(left)[:, 2].max()
        depth = ndi.distance_transform_edt(whole > 0)
        band = np.zeros_like(left)
        band[:, :, top - 24:top - 12] = True
        mask[left & band & (depth <= trim)] = 0
    return mask, ct, affine


def test_the_width_of_a_disc_and_of_a_flat_region():
    y, x = np.mgrid[-20:20.5:0.5, -20:20.5:0.5]
    area, inner, local, front = CL.widths(x ** 2 + y ** 2 <= 36)
    assert area == pytest.approx(12, abs=0.3) and inner == local == pytest.approx(12, abs=0.6)
    area, inner, local, front = CL.widths((np.abs(x) <= 10) & (np.abs(y) <= 2))
    assert local == pytest.approx(4, abs=0.6)
    assert inner == pytest.approx(4, abs=0.6) and area == pytest.approx(2 * np.sqrt(20.5 * 4.5 / np.pi), abs=0.2)


def test_a_region_that_leaks_or_is_absent_has_no_width():
    inside = np.zeros((81, 81), bool)
    assert CL.widths(inside) is None
    inside[:, 38:43] = True                   # a band of 5 pixels, 2.5 mm, that leaves the plane: an open outline, but a local width
    area, inner, local, front = CL.widths(inside)
    assert area is None and inner is None and local == pytest.approx(2.5, abs=0.5)
    inside[:] = False
    inside[2:6, 2:6] = True                   # more than 3 mm away from the path
    assert CL.widths(inside) is None


def test_the_local_width_is_that_of_the_vessel_at_the_path_and_not_of_its_neighbor():
    y, x = np.mgrid[-20:20.5:0.5, -20:20.5:0.5]
    vein, bowel = x ** 2 + y ** 2 <= 25, (x - 15) ** 2 + y ** 2 <= 144
    bridge = (np.abs(y) <= 1.5) & (x >= 0) & (x <= 15)
    area, inner, local, front = CL.widths(vein | bowel | bridge)
    assert area is None and local == pytest.approx(10, abs=0.8)
    flat = (np.abs(y) <= 1.5) & (np.abs(x) <= 12)           # flattened between two wide parts of the same region
    wide = ((x - 17) ** 2 + y ** 2 <= 49) | ((x + 17) ** 2 + y ** 2 <= 49)
    assert CL.widths(flat | wide)[2] == pytest.approx(3, abs=0.6)


def test_the_ct_keeps_its_width_when_the_mask_is_too_narrow():
    whole = CL.vessel(*_args(*scene()), "vein", 60.0)
    thin = CL.vessel(*_args(*scene(trim=5)), "vein", 60.0)
    a, b = CL.compare(whole), CL.compare(thin)
    assert whole["state"] == thin["state"] == "measured"
    assert abs(a["mask_narrowing_pct"] - a["ct_narrowing_there_pct"]) < 12
    assert b["mask_narrowing_pct"] > a["mask_narrowing_pct"] + 25
    assert b["ct_mm"] == pytest.approx(b["ct_reference_mm"], rel=0.25) and b["ct_mm"] > b["mask_mm"] + 4


def test_a_vein_that_is_really_narrow_is_narrow_on_the_ct():
    """The positive control: the vessel itself is flattened over 12 mm, in the CT and in the mask."""
    mask, ct, affine = scene(trim=6)
    ct = ndi.gaussian_filter(np.where(mask > 0, 150.0, 60.0).astype(np.float32), 0.6)
    found = CL.compare(CL.vessel(mask, INDEX, ct, affine, "vein", 60.0), "local")
    assert found["mask_narrowing_pct"] > 50 and found["ct_narrowing_there_pct"] > 50 and found["ct_narrowing_pct"] > 50
    kept = CL.compare(CL.vessel(*_args(*scene(trim=6)), "vein", 60.0), "local")
    assert kept["mask_narrowing_pct"] > 50 and kept["ct_narrowing_pct"] < 25


def test_a_bright_disc_behind_a_narrow_vein_is_not_counted_as_vein():
    mask, ct, affine = scene(trim=6)
    ct = ndi.gaussian_filter(np.where(mask > 0, 150.0, 60.0).astype(np.float32), 0.6)
    vein = mask > 0
    left = np.argwhere(mask == INDEX["iliac_vena_left"])
    top, back = left[:, 2].max(), left[:, 1].max()
    behind = np.zeros_like(vein)
    behind[:, back - 12:, top - 24:top - 12] = True                                   # the disc space at the height of the narrow part
    behind &= ~vein
    bodies = mask.copy()
    for low, high in ((max(top - 60, 0), top - 24), (top - 12, mask.shape[2])):
        block = np.zeros_like(vein)
        block[:, back + 1:, low:high] = True
        bodies[block & (bodies == 0)] = INDEX["vertebrae_L5"]
    bright = np.where(behind, 140.0, ct).astype(np.float32)
    base = CL.compare(CL.vessel(mask, INDEX, ct, affine, "vein", 60.0), "local")
    filled = CL.spine(bodies, INDEX, (1.0, 1.0, 1.0))
    middle = filled[:, back + 6:-10, top - 18]
    assert middle.mean() > 0.95 and not (filled & vein)[:, : back - 14].any()
    open_disc = CL.compare(CL.vessel(mask, INDEX, bright, affine, "vein", 60.0), "local")
    with_spine = CL.compare(CL.vessel(bodies, INDEX, bright, affine, "vein", 60.0), "local")
    assert base["ct_narrowing_there_pct"] > 50 and open_disc["ct_narrowing_there_pct"] < 40
    assert with_spine["ct_mm"] < open_disc["ct_mm"]


def beside_bone(rim_hu):
    """The vein, 16 mm wide, lies on a vertebra whose bright outer layer of 2 mm has no label."""
    mask, ct, affine = scene()
    back = np.argwhere(mask == INDEX["iliac_vena_left"])[:, 1].max()
    bone = np.zeros(mask.shape, bool)
    bone[:, back + 1:] = True
    volume, bright = mask.copy(), np.where(bone, rim_hu, ct).astype(np.float32)
    volume[:, back + 3:][volume[:, back + 3:] == 0] = INDEX["vertebrae_L5"]
    return volume, INDEX, bright, affine


@pytest.mark.parametrize("settings", ({"bone_mm": 2.0}, {"below_bone": True}, {"bone_mm": 1.5, "below_bone": True}))
def test_the_bright_edge_of_the_bone_is_kept_out_of_the_lumen(settings):
    def width(**k):
        r = CL.vessel(*beside_bone(400.0), "vein", 60.0, **k)
        shaft = np.asarray(r["s_mm"]) > np.max(r["s_mm"]) - 25                       # away from the confluence, where the vein is a straight tube
        return np.array([np.nan if v is None else v for v in r["ct_front_mm"]], float)[shaft]
    plain, kept = width(), width(**settings)
    assert np.isfinite(plain).all() and np.isfinite(kept).all()
    assert np.median(plain) > 16 + 1.25                                             # without the settings, the bone is counted as vein
    assert np.median(kept) == pytest.approx(16, abs=0.5)


def before_a_disc(height):
    """The vein, 16 mm wide, lies on two vertebrae. The disc space between them is `height` mm high, as bright as the vein, and has no label."""
    mask, ct, affine = scene()
    left = np.argwhere(mask == INDEX["iliac_vena_left"])
    back, middle = left[:, 1].max(), int(left[:, 2].min()) + 24
    disc = np.zeros(mask.shape, bool)
    disc[:, back + 1:, middle:middle + height] = True
    volume = mask.copy()
    volume[:, back + 1:][(volume[:, back + 1:] == 0) & ~disc[:, back + 1:]] = INDEX["vertebrae_L5"]
    ct = np.where(volume == INDEX["vertebrae_L5"], 400.0, np.where(disc, 150.0, ct)).astype(np.float32)
    return volume, INDEX, ct, affine


@pytest.mark.parametrize("height, full", ((13, True), (13, False), (24, True)))
def test_a_disc_as_bright_as_the_vein_is_filled_up_to_the_front_of_the_vertebrae(height, full):
    r = CL.vessel(*before_a_disc(height), "vein", 60.0, full_disc=full)
    s, w = np.asarray(r["s_mm"]), np.array([np.nan if v is None else v for v in r["ct_front_mm"]], float)
    shaft = w[(s > s.max() - 36) & (s < s.max() - 2)]
    if full and height <= 2 * CL.DISC_MM:
        assert np.nanmax(shaft) == pytest.approx(16, abs=0.75)
    else:                                                                             # the ball alone leaves a hollow; a space higher than a disc stays open
        assert not np.nanmax(shaft) <= 16 + 1.5


def test_the_side_of_a_vertebra_is_not_filled():
    """Only spaces between bone above and bone below are filled, so a vein in the groove beside a vertebra stays lumen."""
    bone = np.zeros((40, 40, 60), bool)
    bone[10:30, 20:, 5:25] = bone[10:30, 20:, 35:55] = True                            # two bodies, 10 mm apart
    bone[30:38, 28:, 5:25] = True                                                      # a process at the side of the lower one
    filled = CL.between_bones(bone, (1.0, 1.0, 1.0))
    assert filled[10:30, 20:, 25:35].all() and not (filled & ~bone)[:, :20].any()
    assert not (filled & ~bone)[30:].any() and not (filled & ~bone)[:10].any()


def test_without_bone_the_new_settings_change_nothing_and_off_is_the_published_reading():
    args = (*_args(*scene()), "vein", 60.0)
    base = CL.vessel(*args)
    assert CL.vessel(*args, bone_mm=0.0, below_bone=False, full_disc=False) == base == CL.vessel(*args, bone_mm=1.5) == CL.vessel(*args, below_bone=True)
    assert CL.vessel(*args, full_disc=True) == base


def test_a_vein_that_is_brighter_at_the_confluence_keeps_its_width_beside_bone():
    """Contrast mixes at the confluence. A limit close above the median of the vein would cut into the vein there; halfway to the bone does not."""
    volume, index, ct, affine = beside_bone(400.0)
    vein = np.isin(volume, [INDEX[n] for n in VEINS])
    low = np.where(vein, 105.0, np.where(ct > 200, ct, 60.0)).astype(np.float32)
    top = np.argwhere(volume == INDEX["iliac_vena_left"])[:, 2].max()
    mixed = low.copy()
    mixed[:, :, top - 12:top + 12][vein[:, :, top - 12:top + 12]] = 135.0
    even, bright = (np.array([np.nan if v is None else v for v in CL.vessel(volume, index, c, affine, "vein", 60.0, below_bone=True)["ct_front_mm"]], float) for c in (low, mixed))
    assert np.nanmax(np.abs(even - bright)) <= 1.0


@pytest.mark.parametrize("bone_hu, limited", ((400.0, True), (190.0, False)))
def test_the_limit_is_not_used_where_bone_is_hardly_brighter_than_the_vessel(bone_hu, limited):
    volume, index, ct, affine = beside_bone(bone_hu)
    spine = CL.spine(volume, index, (1.0, 1.0, 1.0))
    assert np.isfinite(CL.limit_below(ct, spine, 150.0, 60.0)) == limited
    if limited:
        assert CL.limit_below(ct, spine, 150.0, 60.0) == pytest.approx(275, abs=2)
    assert CL.limit_below(ct, np.zeros_like(spine), 150.0, 60.0) == np.inf


def test_the_strict_threshold_reads_the_same_vessel_a_little_smaller():
    record = CL.vessel(*_args(*scene()), "vein", 60.0)
    half, strict = CL.compare(record, "local"), CL.compare(record, "local", "strict")
    assert record["strict_hu"] > record["threshold_hu"]
    assert half["ct_reference_mm"] - 2 < strict["ct_reference_mm"] <= half["ct_reference_mm"]


def _args(mask, ct, affine):
    return mask, INDEX, ct, affine


def test_a_dark_vein_is_not_measured_and_a_neighboring_artery_is_not_vein():
    mask, ct, affine = scene(vein_hu=90.0)
    assert CL.vessel(mask, INDEX, ct, affine, "vein", 60.0)["state"] == "not bright enough"
    mask, ct, affine = scene()
    base = CL.compare(CL.vessel(mask, INDEX, ct, affine, "vein", 60.0))
    left = mask == INDEX["iliac_vena_left"]
    beside = np.roll(left, 17, axis=1) & (mask == 0)
    beside[:, :17] = False
    ct2, mask2 = np.where(beside, 200.0, ct).astype(np.float32), mask.copy()
    mask2[beside] = INDEX["iliac_artery_left"]
    touched = CL.compare(CL.vessel(mask2, INDEX, ct2, affine, "vein", 60.0))
    assert touched["ct_reference_mm"] == pytest.approx(base["ct_reference_mm"], abs=1.5)


def test_the_front_to_back_width_ignores_a_neighbor_at_the_side():
    step = CL.EM2.PLANE_STEP_MM
    n = int(round(CL.EM2.PLANE_HALF_MM / step))
    u, v = np.meshgrid(np.arange(-n, n + 1) * step, np.arange(-n, n + 1) * step, indexing="ij")
    flat = (np.abs(u) <= 2) & (np.abs(v) <= 7)                                   # 4 mm from front to back, 14 mm wide
    neighbor = u ** 2 + (v - 13) ** 2 <= 49                                      # a wide vessel at its side, joined to it
    alone, beside = CL.widths(flat, (1.0, 0.0)), CL.widths(flat | neighbor, (1.0, 0.0))
    assert alone[3] == pytest.approx(4.5, abs=0.3) and beside[3] == pytest.approx(alone[3], abs=1e-9)
    assert CL.widths(flat, (0.0, 1.0))[3] == pytest.approx(14.5, abs=0.3)        # along the other axis, the long side
    assert CL.across(np.ones_like(flat), (n, n), np.array([1.0, 0.0])) is None   # a line that leaves the plane has no length


def test_the_planes_know_the_front_to_back_axis():
    down = np.column_stack([np.zeros(30), np.zeros(30), -np.arange(30.0)])       # a line along the body axis
    for _, front in CL.planes(down):
        assert np.hypot(*front) == pytest.approx(1)
