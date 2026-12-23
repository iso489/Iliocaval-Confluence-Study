#!/usr/bin/env python3
"""Automated contrast phase of every examination, from the organ medians already measured.

    python phase_estimate.py --measures DIR --classifier contrast_phase_classifiers_2024_07_19.pkl --out phases.csv

TotalSegmentator's own classifier (`totalseg_get_phase`): five gradient-boosted models that read the median
attenuation of 16 structures and return the time after injection in seconds; the phase boundaries are the
tool's. Two differences from the tool: the medians come from the 1.5-mm labels, not the 3-mm labels, and
the four head and neck vessels are set to zero, which the tool does when the brain is not in the scan.
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import pickle

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("build_tables", HERE / "build_tables.py")
BT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BT)

ORGANS = ("liver", "pancreas", "urinary_bladder", "gallbladder", "heart", "aorta", "inferior_vena_cava",
          "portal_vein_and_splenic_vein", "iliac_vena_left", "iliac_vena_right", "iliac_artery_left",
          "iliac_artery_right", "pulmonary_vein", "brain", "colon", "small_bowel")
VEINS = ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right")


def phase(seconds):
    """The tool's boundaries (pi_time_to_phase in version 2.17.0)."""
    for limit, name in ((10, "unenhanced"), (30, "early arterial"), (60, "late arterial")):
        if seconds < limit:
            return name
    return "portal venous or later"


def features(record):
    organs = record["attenuation"]["organs"]
    return [float((organs.get(n) or {}).get("median") or 0.0) for n in ORGANS] + [0.0] * 4


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("measures", "classifier", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    records = [r for r in BT.read(args.measures) if r["status"] == "ok"]
    models = pickle.load(open(args.classifier, "rb"))      # part of the TotalSegmentator package
    x = np.array([features(r) for r in records])
    seconds = np.stack([np.asarray(m.predict(x), float) for m in models.values()])
    frame = pd.DataFrame({"cohort": [r["cohort"] for r in records], "case": [r["case"] for r in records],
                          "seconds": seconds.mean(axis=0).round(2), "seconds_sd": seconds.std(axis=0).round(3),
                          "brain_in_scan": [(r["attenuation"]["organs"].get("brain") or {}).get("n", 0) > 0 for r in records]})
    frame["phase"] = frame.seconds.map(phase)
    frame.to_csv(args.out, index=False)
    print(f"finished: {len(frame)} examinations")
    print(pd.crosstab(frame.cohort, frame.phase))


if __name__ == "__main__":
    main()
