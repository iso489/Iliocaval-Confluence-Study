"""Known-answer tests for the junctions between labels that divide one structure (synthetic data only)."""
import importlib.util
import pathlib

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("structure_junctions", HERE / "structure_junctions.py")
SJ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SJ)
SPACING = (1.5, 1.5, 1.5)


def tubes(planes, filling=0):
    """Label 2 below and label 1 above, with `planes` planes of `filling` between them; the scan has 60 planes."""
    v = np.zeros((20, 20, 60), np.uint8)
    v[8:12, 8:12, 10:30] = 2
    v[8:12, 8:12, 30:30 + planes] = filling
    v[8:12, 8:12, 30 + planes:50] = 1
    return v


def test_labels_that_touch_are_linked():
    assert SJ.junction(tubes(0), 1, 2, SPACING) == {"n": [320, 320], "linked": True}


@pytest.mark.parametrize("planes", [1, 3])
def test_the_gap_has_its_width_its_content_and_its_place(planes):
    out = SJ.junction(tubes(planes), 1, 2, SPACING)
    assert not out["linked"] and out["gap_mm"] == pytest.approx(1.5 * planes) and out["between"] == 1
    assert out["end_mm"] == pytest.approx(1.5 * min(29, 59 - (30 + planes)))


def test_a_gap_filled_by_another_label_is_told_apart_from_background():
    out = SJ.junction(tubes(3, filling=7), 1, 2, SPACING)
    assert not out["linked"] and out["between"] == 0


def test_an_absent_label_has_no_junction():
    assert SJ.junction(tubes(3), 1, 9, SPACING) == {"n": [16 * 17, 0]}


def test_a_small_piece_of_a_label_can_carry_the_connection_but_is_not_the_gap():
    v = tubes(3)
    v[9, 9, 31] = 2                      # a separate piece of label 2 inside the gap: planes 30 and 32 stay empty
    out = SJ.junction(v, 1, 2, SPACING)
    assert not out["linked"] and out["gap_mm"] == pytest.approx(4.5)
    v[9, 9, 30:33] = 2
    assert SJ.junction(v, 1, 2, SPACING)["linked"]


def test_every_pair_is_named_once_and_the_first_two_agree_with_the_main_code():
    assert len(set(SJ.ALL)) == len(SJ.ALL) == 21
    index = {name: k for k, name in enumerate(SJ.NAMES, 1)}
    v = tubes(2)
    v = np.where(v == 1, index["inferior_vena_cava"], np.where(v == 2, index["iliac_vena_right"], 0)).astype(np.uint8)
    old = SJ.EM2.junctions(v, {**index}, SPACING)["ivc_rciv"]
    new = SJ.junctions(v, index, SPACING)["inferior_vena_cava to iliac_vena_right"]
    assert (old["linked"], old["gap_mm"]) == (new["linked"], pytest.approx(new["gap_mm"]))
