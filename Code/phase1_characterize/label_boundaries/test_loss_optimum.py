"""The score that minimizes the training loss where the labels disagree."""
import importlib.util
import pathlib

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("loss_optimum", HERE / "loss_optimum.py")
LO = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LO)
SMALL = {"patch": 4096, "batch": 2, "classes": 3, "vessel": 260, "unsure": 6}


def test_the_equation_gives_the_minimum_of_the_whole_loss():
    d = LO.table(81084.38789, 1225.125)
    assert len(d) == 2 * len(LO.SHARES)
    assert (d.score - d.score_whole_loss).abs().max() < 0.01 and (d.score - d.score_whole_loss_by_patch).abs().max() < 0.01


def test_a_minority_is_suppressed_and_a_majority_is_raised():
    d = LO.table(81084.38789, 1225.125)
    for _, part in d.groupby("network"):
        assert (part.score[part.share < 0.5] < part.share[part.share < 0.5]).all() and (part.score[part.share > 0.5] > part.share[part.share > 0.5]).all()
        assert part.score.is_monotonic_increasing and part.score[part.share.eq(0.5)].item() == pytest.approx(0.5)
        low, high = (part.score[part.share.eq(q)].item() for q in (0.25, 0.75))
        assert low == pytest.approx(1 - high)                          # the two sides mirror each other


def test_without_the_dice_score_the_best_score_is_the_share():
    for share in (0.1, 0.3, 0.8):
        assert LO.best_score(share, 1.0, 1e9, 1.0) == pytest.approx(share, abs=1e-6)


def test_less_of_the_vessel_in_the_patches_moves_the_score_farther_from_the_share():
    whole, half = (LO.best_score(0.3, 2 * 128 ** 3, 18, 2 * v) for v in (24025, 12000))
    assert half < whole < 0.3


def test_the_loss_is_that_of_nnunet():
    """The same batch in nnU-Net's own loss: every label of the two patches, weighted by its probability."""
    torch = pytest.importorskip("torch")
    loss = pytest.importorskip("nnunetv2.training.loss.compound_losses")
    dice = pytest.importorskip("nnunetv2.training.loss.dice")
    size, share, large = SMALL["patch"], 0.3, 40.0
    sure, unsure = SMALL["vessel"] - SMALL["unsure"], SMALL["unsure"]
    for pooled in (True, False):
        own = loss.DC_and_CE_loss({"batch_dice": pooled, "smooth": LO.SMOOTH, "do_bg": False, "ddp": False}, {}, weight_ce=1, weight_dice=1, dice_class=dice.MemoryEfficientSoftDiceLoss)
        for p in (0.1, 0.4, 0.8):
            net = torch.zeros((2, 1 + SMALL["classes"], size, 1, 1), dtype=torch.float64)
            net[:, 0, sure:] = large                                    # everything else is background
            net[:, 1, :sure] = large
            place = slice(sure, sure + unsure)
            net[:, :, place] = -large
            net[:, 0, place], net[:, 1, place] = float(np.log(1 - p)), float(np.log(p))
            total = 0.0
            for first in (0, 1):
                for second in (0, 1):
                    target = torch.zeros((2, 1, size, 1, 1), dtype=torch.float64)
                    target[:, :, :sure] = 1
                    target[0, :, place], target[1, :, place] = first, second
                    total += (share if first else 1 - share) * (share if second else 1 - share) * float(own(net, target))
            assert total == pytest.approx(LO.expected_loss(p, share, pooled=pooled, **SMALL) - (SMALL["classes"] - 1) / SMALL["classes"], abs=1e-6)
