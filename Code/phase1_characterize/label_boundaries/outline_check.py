#!/usr/bin/env python3
"""Two outlines of the lumen in the same examinations: does the edge of the spine change the narrowing?

    python outline_check.py --first PLAIN.jsonl [...] --second CORRECTED.jsonl [...] --out outline_check.csv

Both inputs are outputs of ct_lumen.py, the first without and the second with its settings beside the spine (CLEAR_OF_THE_SPINE).
The narrowing from front to back is that of the main analysis: the narrowest point of the lumen near the junction against its median
farther along. A vessel counts only if it was measured with both outlines. All others are counted as "one outline only".
"""
from __future__ import annotations

import argparse
import gzip
import json

import ct_lumen as CL
import numpy as np
import pandas as pd

THRESHOLDS = {"midpoint": "ct", "strict": "strict"}


def read(paths):
    records = []
    for path in paths:
        with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as f:
            records += [json.loads(line) for line in f if line.strip()]
    return records


def by_examination(records):
    failed = [r["case"] for r in records if r["status"] != "ok"]
    if failed:
        raise ValueError(f"{len(failed)} examinations failed, for example {failed[0]}")
    out = {(r["cohort"], r["case"]): r for r in records}
    if len(out) != len(records):
        raise ValueError("an examination occurs twice")
    return out


def compare_runs(first, second):
    first, second = by_examination(first), by_examination(second)
    if set(first) != set(second):
        raise ValueError("the two runs do not hold the same examinations")
    rows = []
    for vessel in ("vein", "artery"):
        for name, source in THRESHOLDS.items():
            pairs = np.array([[CL.compare(run[key][vessel], "front", source).get("ct_narrowing_pct", np.nan) for run in (first, second)] for key in sorted(first)], float)
            seen = np.isfinite(pairs)
            both, (a, b) = seen.all(1), pairs[seen.all(1)].T
            values = {"examinations": int(both.sum()), "measured with one outline only": int((seen.any(1) & ~both).sum())}
            if both.any():
                values.update({"narrowing, first outline": np.median(a), "narrowing, second outline": np.median(b), "median change": np.median(b - a), "largest change": np.abs(b - a).max(),
                               "narrowed above 50 percent, first outline": int((a > 50).sum()), "narrowed above 50 percent, second outline": int((b > 50).sum()),
                               "changed side of 50 percent": int(((a > 50) != (b > 50)).sum())})
            rows += [{"vessel": vessel, "threshold": name, "quantity": k, "value": v} for k, v in values.items()]
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", nargs="+", required=True)
    parser.add_argument("--second", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    table = compare_runs(read(args.first), read(args.second))
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
