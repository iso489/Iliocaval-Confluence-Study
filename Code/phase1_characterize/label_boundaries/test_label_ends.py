"""The width at the boundary of two labels, and the share of the contact that a prediction keeps."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(HERE))
_spec = importlib.util.spec_from_file_location("mechanism_analyses", HERE / "mechanism_analyses.py")
M = importlib.util.module_from_spec(_spec)
sys.modules["mechanism_analyses"] = M
_spec.loader.exec_module(M)


def path(at_boundary, trunk=20.0, branch=12.0, joined=True, length=120):
    """A trunk of 60 mm and a branch, with another diameter within 3 mm of the boundary."""
    s = np.arange(float(length))
    d = np.where(s < 60, trunk, branch)
    d[(s >= 57) & (s < 63)] = at_boundary
    return {"state": "ok", "joined": joined, "path": {"s_mm": s.tolist(), "d_mm": d.tolist(), "label": np.where(s < 60, 1, 2).tolist()}}


def test_the_width_refers_to_the_narrower_side():
    assert M.boundary_width(path(12.0)) == pytest.approx(100)
    assert M.boundary_width(path(3.0)) == pytest.approx(25)
    assert M.boundary_width(path(20.0)) == pytest.approx(100 * 20 / 12)      # a wide mouth is not cut off at 100%


def test_labels_that_are_not_joined_have_no_width_and_a_short_side_is_missing():
    assert M.boundary_width({"state": "ok", "joined": False}) == 0
    assert np.isnan(M.boundary_width({"state": "a label is absent"}))
    assert np.isnan(M.boundary_width(path(12.0, length=75)))                 # the branch ends 15 mm beyond the boundary


def test_the_groups_hold_what_their_names_say():
    pairs = [("none", 12.0), (12.0, 3.0), (12.0, "none"), (10.8, 10.8)] * 5
    make = lambda d: {"state": "ok", "joined": False} if d == "none" else path(d)  # noqa: E731
    records = [{"case": f"s{i}", "junctions": {"left iliac vein": {"annotation": make(a), "prediction": make(p)}}} for i, (a, p) in enumerate(pairs)]
    origins = [{"case": f"s{i}", "junctions": {"left iliac vein": {"state": "ok", "annotation": {"core_hu": [120, 90 if i % 2 else 130]}}}} for i in range(len(pairs))]
    out = M.label_ends(records, origins, {f"s{i}": "train" for i in range(len(pairs))}).set_index(["group", "source", "quantity"])
    assert out.loc[("all", "annotation", "not joined"), "events"] == 5
    assert out.loc[("all", "annotation", "80 percent or more"), "events"] == 15
    lost = out.loc[("annotation at 80 percent or more", "prediction", "not joined or below 50 percent")]
    assert (lost.events, lost.n) == (10, 15)
    both = out.loc[("joined in both", "prediction minus annotation", "width at the boundary")]
    assert both.n == 10 and both["median"] == pytest.approx(-37.5)           # five pairs fall by 75 points, five by none


def test_the_contact_kept_is_that_of_the_same_ct():
    side = lambda area: {"n": [500, 500], "area_mm2": area, "touch": area > 0}  # noqa: E731
    vein = "inferior_vena_cava to iliac_vena_left"
    apart = {vein: 40, "aorta to iliac_artery_left": 4, "heart to aorta": 20, "superior_vena_cava to brachiocephalic_vein_left": 2}
    kept = {vein: 40.0, "aorta to iliac_artery_left": 90.0, "heart to aorta": 45.0, "superior_vena_cava to brachiocephalic_vein_left": 100.0}
    size = dict(zip(apart, (100.0, 200.0, 300.0, 150.0)))
    records = [{"case": f"s{i}", "junctions": {j: {"annotation": side(size[j] if i >= apart[j] else 0.0), "prediction": side(size[j] * kept[j] / 100 if i >= apart[j] else 0.0)} for j in apart}} for i in range(100)]
    out = M.contact_area(records, {f"s{i}": "train" for i in range(100)}).set_index(["junction", "quantity"])
    assert out.loc[(vein, "labels do not touch, annotation"), "events"] == 40
    share = out.loc[(vein, "contact area kept, percent")]
    assert share.n == 60 and share["median"] == pytest.approx(40)
    assert out.loc[(vein, "more than half of the contact area lost"), "events"] == 60
    assert out.loc[("the other junctions", "contact area kept, percent: range of the medians"), ["lowest", "highest"]].tolist() == [45, 100]
    assert out.loc[("all junctions", "rank correlation, annotations that do not touch and contact area kept"), "rho"] == pytest.approx(-1)
