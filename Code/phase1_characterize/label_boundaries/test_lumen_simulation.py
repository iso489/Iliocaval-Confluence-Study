"""lumen_simulation.py: the width on the CT finds a true stenosis and is not misled by a mask that is too narrow."""
import importlib.util
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("lumen_simulation", HERE / "lumen_simulation.py")
LS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LS)


@pytest.mark.parametrize("seed", [0, 1])
def test_a_wide_vein_under_a_pinched_mask_is_wide_and_a_stenosis_is_found(seed):
    wide, narrow = (LS.one((LS.CONTRAST_HU[0], true, "10 mm farther along", True, seed)) for true in (14.0, 3.0))
    assert wide["mask_narrowing_pct"] > 50 > wide["ct_narrowing_pct"] and wide["front_narrowing_pct"] < 20
    assert narrow["ct_narrowing_pct"] > 50 and narrow["front_narrowing_pct"] > 50
