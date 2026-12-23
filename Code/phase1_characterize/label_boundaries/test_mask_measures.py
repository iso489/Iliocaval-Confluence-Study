"""Connectivity rules, contact area, offsets, and the size of the cuts in the training labels."""
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import label_experiment as LE  # noqa: E402
import mask_measures as MM  # noqa: E402

sys.path.remove(str(HERE))


def _pair(shift):
    a, b = np.zeros((12, 12, 12), bool), np.zeros((12, 12, 12), bool)
    a[2:5, 2:5, 6:9] = True
    x, y, z = shift
    b[2 + x:5 + x, 2 + y:5 + y, 3 - z:6 - z] = True
    return [a, b, np.zeros_like(a)]


@pytest.mark.parametrize("shift, expected", [((0, 0, 0), "dir dir dir"), ((3, 0, 0), "dir dir dis"), ((3, 3, 0), "dir dis dis"), ((0, 0, 1), "dis dis dis")])
def test_faces_edges_and_corners_are_told_apart(shift, expected):
    c = MM.classes(_pair(shift))
    assert " ".join(c[f"class{k}"][:3] for k in (26, 18, 6)) == expected


def test_the_other_branch_can_carry_the_connection():
    a, b, r = _pair((0, 0, 1))
    r[2, 2, 5] = True
    assert MM.classes([a, b, r])["class6"] == "right_iliac_mediated"


def test_the_shared_area_is_that_of_the_faces_on_any_grid():
    a, b, _ = _pair((0, 0, 0))
    assert np.isclose(MM.shared_faces(a, b, np.diag([0.5, 0.8, 3.0, 1])), 9 * 0.4)
    turn = np.array([[np.cos(0.3), -np.sin(0.3), 0], [np.sin(0.3), np.cos(0.3), 0], [0, 0, 1]])
    affine = np.eye(4)
    affine[:3, :3] = turn @ np.diag([0.5, 0.8, 3.0])
    assert np.isclose(MM.shared_faces(b, a, affine), 9 * 0.4)
    assert MM.shared_faces(*_pair((3, 0, 0))[:2], np.eye(4)) == 0


@pytest.mark.parametrize("empty", (1, 2, 4, 7))
def test_a_flat_gap_is_skipped_as_often_as_its_length_predicts(empty):
    """Two stacked blocks: the share of starts that joins them must follow 1 - e/s within one start of 16."""
    a, b = np.zeros((5, 5, 160), bool), np.zeros((5, 5, 160), bool)
    a[:, :, 80 + empty:150], b[:, :, 10:80] = True, True
    r = MM.offsets_of([a, b, np.zeros_like(a)], 0.625)
    assert r["empty_planes"] == empty and r["baseline_class26"] == "disconnected"
    for target in MM.SE.TARGETS_MM:
        share = np.mean([s["class26"] != "disconnected" for s in r["samples"] if s["target_spacing_mm"] == target])
        assert abs(share - max(0, 1 - empty * 0.625 / target)) <= 2 / 16 + 1e-9


def _tree():
    v = np.zeros((30, 30, 40), np.uint8)
    v[10:18, 10:18, 20:40], v[6:14, 10:18, 0:20], v[14:22, 10:18, 0:20] = 1, 3, 2
    return v


def test_the_size_of_a_cut():
    s = LE.cut_size(_tree(), (1.5, 1.5, 1.5))["inferior_vena_cava"]
    assert np.isclose(s["removed_mm3"], 192 * 3.375) and np.isclose(s["contact_mm2"], 64 * 2.25)
