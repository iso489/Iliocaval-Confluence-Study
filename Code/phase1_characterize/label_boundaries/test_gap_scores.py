"""Known-answer tests for the scores inside the gap (synthetic score maps only)."""
import importlib.util
import pathlib
import types

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("gap_scores", HERE / "gap_scores.py")
GS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GS)
IVC, LEFT, RIGHT = GS.VEIN
SPACING = np.array([1.5, 1.5, 1.5])


def scores(gap):
    """A vertical vein: vena cava above, left iliac below, and four planes between them with the scores `gap`."""
    p = np.zeros((len(GS.NAMES), 21, 21, 40))
    p[0] = 1
    column = (slice(8, 13), slice(8, 13))
    for planes, values in ((slice(22, 38), {IVC: 0.98}), (slice(2, 18), {LEFT: 0.98}), (slice(18, 22), gap)):
        for k, v in values.items():
            p[(k, *column, planes)] = v
        p[(0, *column, planes)] = 1 - sum(values.values())
    return p


def test_a_seam_is_joined_by_merging_and_a_void_is_not():
    seam, _ = GS.measure(scores({IVC: 0.3, LEFT: 0.3}), SPACING)            # vein 0.6 in all, background 0.4 wins
    void, _ = GS.measure(scores({IVC: 0.02, LEFT: 0.02}), SPACING)
    assert seam["class26"] == void["class26"] == "disconnected"
    assert seam["merged_joined"] and not void["merged_joined"]
    assert seam["bottleneck"] == pytest.approx(0.6, rel=2e-3) and void["bottleneck"] == pytest.approx(0.04, rel=2e-3)
    assert seam["dominant_gap_mm"] == pytest.approx(6.0) and seam["merged_added"] == pytest.approx(4 / 32)


def test_merging_needs_the_highest_score_and_not_one_half():
    p = scores({IVC: 0.2, LEFT: 0.2})
    artery = GS.NAMES.index("iliac_artery_right")
    p[(artery, slice(8, 13), slice(8, 13), slice(18, 22))] = 0.3
    p[(0, slice(8, 13), slice(8, 13), slice(18, 22))] = 0.3
    out, _ = GS.measure(p, SPACING)                                          # vein 0.4 against 0.3 and 0.3
    assert out["merged_joined"] and not out["threshold"]["0.5"]["joined"] and out["threshold"]["0.3"]["joined"]
    assert out["gap"]["other"] == pytest.approx(0.3) and out["gap"]["vein"] == pytest.approx(0.4)


def test_the_gap_profile_and_its_controls():
    out, _ = GS.measure(scores({IVC: 0.03, LEFT: 0.05, RIGHT: 0.02}), SPACING)
    assert out["gap"]["background"] == pytest.approx(0.9) and out["gap"]["won_by_background"] == 1
    assert out["gap"]["background_at_least_90"] == 1 and out["gap"]["score_iliac_vena_left"] == pytest.approx(0.05)
    assert all(b["background"] == pytest.approx(1.0) for b in out["beside"] if b["n"])
    joined, _ = GS.measure(scores({IVC: 0.7}), SPACING)
    assert joined["class26"] == "direct" and joined["bottleneck"] == 1.0 and "gap" not in joined and joined["contact"]["vein"] > 0.6


def test_no_route_gives_zero():
    p = scores({})
    out, _ = GS.measure(p, SPACING)
    assert out["bottleneck"] == 0.0 and not any(t["joined"] for t in out["threshold"].values())


def test_scores_return_to_the_order_of_the_label_map():
    """nnU-Net predicts in (z, y, x) after a crop and a transposition; an asymmetric map shows any mistake."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    labels = rng.integers(0, len(GS.NAMES), (7, 9, 11))
    labels[:, :2] = 0                                                         # cropped away by nnU-Net
    file_order = labels.transpose(2, 1, 0)
    for forward in ((0, 1, 2), (1, 2, 0)):
        moved = file_order.transpose(forward)
        bounds = [[0, n] for n in moved.shape]
        bounds[forward.index(1)][0] = 2
        cropped = moved[tuple(slice(*b) for b in bounds)]
        logits = torch.zeros((len(GS.NAMES), *cropped.shape))
        for k in range(len(GS.NAMES)):
            logits[k][torch.from_numpy(cropped == k)] = 5.0
        plans = types.SimpleNamespace(transpose_backward=[forward.index(k) for k in range(3)])
        box = (slice(1, 6), slice(3, 8), slice(2, 10))
        p, differs = GS.boxed_scores(logits, plans, {"bbox_used_for_cropping": bounds}, labels, box)
        assert differs == 0 and p.shape[1:] == (5, 5, 8)
        with pytest.raises(ValueError, match="voxels differ"):
            GS.boxed_scores(logits, plans, {"bbox_used_for_cropping": bounds}, labels[::-1], box)
        with pytest.raises(ValueError, match="cropped away"):
            GS.boxed_scores(logits, plans, {"bbox_used_for_cropping": bounds}, labels, (slice(1, 6), slice(1, 8), slice(2, 10)))
