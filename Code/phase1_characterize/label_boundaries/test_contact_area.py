"""contact_area.py: the area of the faces that two labels share, against a count by hand."""
import importlib.util
import itertools
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE))
_spec = importlib.util.spec_from_file_location("contact_area", HERE / "contact_area.py")
CA = importlib.util.module_from_spec(_spec)
sys.modules["contact_area"] = CA
_spec.loader.exec_module(CA)


def test_two_blocks_share_one_face():
    v = np.zeros((12, 12, 12), np.uint8)
    v[2:6, 3:8, 2:6], v[2:6, 3:8, 6:9] = 1, 2
    area, touch = CA.contacts(v, (1.0, 2.0, 3.0), 3)
    assert area[1, 2] == area[2, 1] == 4 * 5 * 1.0 * 2.0 and touch[1, 2] and not touch[1, 3]


def test_an_edge_touches_but_has_no_area():
    v = np.zeros((6, 6, 6), np.uint8)
    v[2, 2, 2], v[3, 3, 2], v[5, 5, 5] = 1, 2, 3
    area, touch = CA.contacts(v, (1.5, 1.5, 1.5), 3)
    assert area[1, 2] == 0 and touch[1, 2] and not touch[1, 3]


def test_random_labels_against_a_count_voxel_by_voxel():
    v, spacing = np.random.default_rng(3).integers(0, 4, (5, 6, 7)).astype(np.uint8), (1.0, 2.0, 5.0)
    area, touch = np.zeros((4, 4)), np.zeros((4, 4), bool)
    for p in np.ndindex(v.shape):
        for o in itertools.product((-1, 0, 1), repeat=3):
            q = tuple(np.add(p, o))
            if o == (0, 0, 0) or min(q) < 0 or any(a >= b for a, b in zip(q, v.shape)) or not v[p] or not v[q] or v[p] == v[q]:
                continue
            touch[v[p], v[q]] = True
            if sum(map(abs, o)) == 1:
                area[v[p], v[q]] += np.prod([s for s, x in zip(spacing, o) if not x])
    found = CA.contacts(v, spacing, 3)
    assert np.allclose(found[0], area) and (found[1] == touch).all()


def test_the_junctions_are_those_of_the_vascular_network():
    assert len(CA.PAIRS) == 16 and ("inferior_vena_cava", "iliac_vena_left") in CA.PAIRS and ("esophagus", "stomach") not in CA.PAIRS
