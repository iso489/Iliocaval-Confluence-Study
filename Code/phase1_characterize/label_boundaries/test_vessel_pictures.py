"""The outline of the lumen in Figure 4a: what is drawn is what is measured (synthetic data only)."""
import json
import pathlib
import sys

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(pathlib.Path(__file__).parent)]
import figure_pictures as FP  # noqa: E402
from test_ct_lumen import INDEX, before_a_disc, scene  # noqa: E402


def examination(folder, volume, ct, affine):
    """An examination on disk as the figures read it, with a piece of muscle of 60 HU at the edge."""
    index = {**INDEX, "iliopsoas_left": 20, "iliopsoas_right": 21}
    volume, ct = volume.copy(), ct.copy()
    volume[:2, :2, :], ct[:2, :2, :] = 20, 60.0
    nib.save(nib.Nifti1Image(volume.astype(np.uint8), affine), folder / "native_multilabel.nii.gz")
    nib.save(nib.Nifti1Image(ct.astype(np.float32), affine), folder / "ct.nii.gz")
    (folder / "internal_labels.json").write_text(json.dumps({"total_class_map": {str(i): n for n, i in index.items()}}))
    return FP.Case(folder)


def test_only_the_piece_that_is_measured_is_drawn(tmp_path):
    """A bright layer behind the vein, with muscle between them, is above the threshold but is not the vein. It is not outlined."""
    volume, ct, affine = scene()
    behind = np.argwhere(volume > 0)[:, 1].max() + 4
    ct = ct.copy()
    ct[:, behind:behind + 5] = 150.0
    r = FP.straight(examination(tmp_path, volume, ct, affine), "vein", sections=True)
    several = 0
    for q in r["planes"].values():
        assert ndi.label(q["strict"])[1] == 1 and q["strict"][FP.anchor(q["strict"])]
        several += ndi.label(q["above_threshold"])[1] > 1
        assert not (q["strict"] & ~q["above_threshold"]).any()
        assert not (q["shown"] & ~q["strict"]).any() and FP.edges(q["shown"], q["up"]) == FP.edges(q["strict"], q["up"])
    assert several                                                          # the layer was there, so the test can fail


@pytest.mark.parametrize("outline, bulge", ((None, True), (FP.CLEAR_OF_THE_SPINE, False)))
def test_the_drawn_outline_follows_the_rule_it_is_given(tmp_path, outline, bulge):
    volume, index, ct, affine = before_a_disc(13)
    r = FP.straight(examination(tmp_path, volume, ct, affine), "vein", **({} if outline is None else {"outline": outline}))
    s = r["s"]
    shaft = r["strict"][(s > s.max() - 36) & (s < s.max() - 2)]
    width = shaft[:, 0] - shaft[:, 1]
    assert (np.nanmax(width) > np.nanmedian(width) + 1.5) == bulge


def test_tissue_beyond_a_thin_bridge_is_not_drawn_and_the_width_stays():
    """A vein of 8 by 16 mm and a patch of 6 mm beside it. Joined by a bridge of 3 mm, the patch is left out. Joined by its full height, it belongs to the lumen."""
    region = np.zeros((81, 81), bool)                                                 # 0.5 mm per point, front and back along the first axis
    region[32:49, 24:57] = True
    region[34:47, 63:76] = True
    thin, wide = region.copy(), region.copy()
    thin[37:43, 57:63], wide[34:47, 57:63] = True, True
    shown = FP.within_reach(thin)
    assert not shown[:, 63:].any() and (shown[:, :57] == thin[:, :57]).all()
    assert FP.edges(shown, (1.0, 0.0)) == FP.edges(thin, (1.0, 0.0))
    assert (FP.within_reach(wide) == wide).all()


def test_a_vessel_thinner_than_the_disc_is_drawn_as_it_was_measured():
    region = np.zeros((81, 81), bool)
    region[38:43, 20:61] = True
    assert (FP.within_reach(region) == region).all()
