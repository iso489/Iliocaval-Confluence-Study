"""boundary_profile.py and mechanism_analyses.boundary_width: the width of the mask where one label meets the next."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("boundary_profile", HERE / "boundary_profile.py")
BP = importlib.util.module_from_spec(_spec)
sys.modules["boundary_profile"] = BP
_spec.loader.exec_module(BP)
sys.path.append(str(HERE))
import mechanism_analyses as MA  # noqa: E402

STEP = 1.5
VEIN = BP.GO.JUNCTIONS["left iliac vein"]
TRUNK, BRANCH = (BP.GO.VESSELS.index(n) + 1 for n in VEIN[:2])


def labels(half, hole=()):
    """A vessel along the third axis; the trunk is above plane 40, `half` gives its half-width in voxels in the lowest planes."""
    v = np.zeros((60, 60, 90), np.uint8)
    for z in range(5, 85):
        w = half[z - 40] if 0 <= z - 40 < len(half) else 6
        v[30 - w : 31 + w, 30 - w : 31 + w, z] = TRUNK if z >= 40 else BRANCH
    v[:, :, list(hole)] = 0
    return v


def width(*args, **kwargs):
    return MA.boundary_width(BP.junction(VEIN, labels(*args, **kwargs), np.diag([STEP, STEP, STEP, 1.0]), np.full(3, STEP)))


def test_a_pinched_boundary_is_narrow_and_an_even_tube_is_not():
    pinched = BP.junction(VEIN, labels((1, 2, 3, 4)), np.diag([STEP, STEP, STEP, 1.0]), np.full(3, STEP))
    d, label = np.array(pinched["path"]["d_mm"]), np.array(pinched["path"]["label"])
    assert pinched["joined"] and abs(int(np.argmin(d)) - np.flatnonzero(label == 2)[0]) <= 3
    assert width((1, 2, 3, 4)) < 70 and width(()) == pytest.approx(100, abs=3)


def test_a_gap_has_no_width():
    out = BP.junction(VEIN, labels((), hole=(38, 39)), np.diag([STEP, STEP, STEP, 1.0]), np.full(3, STEP))
    assert not out["joined"] and "path" not in out and MA.boundary_width(out) == 0


def test_an_absent_label_and_a_short_vessel_give_no_width():
    empty = labels(())
    empty[empty == BRANCH] = 0
    out = BP.junction(VEIN, empty, np.diag([STEP, STEP, STEP, 1.0]), np.full(3, STEP))
    assert out == {"state": "a label is absent"} and np.isnan(MA.boundary_width(out))
    assert np.isnan(width((), hole=range(5, 32)))
