#!/usr/bin/env python3
"""Search the released training set for examinations of the evaluation cohorts.

    python overlap_compare.py --cohort cohort_volumes.csv --released released_volumes.csv --out DIR

Every evaluation examination is compared with every released examination by the median absolute difference
of the log volumes of their shared complete structures (at least eight), bones and soft organs together.
Two positive controls show how close true pairs are:
  same CT            released examinations, annotated volumes against predicted volumes (--predicted, the folder of the variant released_full)
  same person        two PET/CT examinations of one autoPET participant (bones alone and all structures)
A pair is a candidate when it is at least as close as the median pair of repeated examinations of one person, with all
structures and with bones alone. The same count over pairs of different participants of the cohorts shows how many
candidates chance produces.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

import overlap_fingerprints as OF

MIN_SHARED = 8


def matrix(a, b, names):
    x, y = np.log(a[list(names)].to_numpy(float)), np.log(b[list(names)].to_numpy(float))
    out = np.full((len(x), len(y)), np.nan, np.float32)
    for i in range(len(x)):
        d = np.abs(y - x[i])
        enough = np.isfinite(d).sum(axis=1) >= MIN_SHARED
        if enough.any():
            out[i, enough] = np.nanmedian(d[enough], axis=1)
    return out


def candidates(across, within, same):
    """Examinations with a candidate among the released cases, among other participants, and among their own repeats.

    Each argument but `same` holds the two distance matrices (all structures, bones). NaN compares as not close.
    """
    upper = np.triu(np.ones_like(same), 1)
    cuts = [float(np.nanmedian(w[same & upper])) for w in within]
    close = lambda pair: (pair[0] <= cuts[0]) & (pair[1] <= cuts[1])  # noqa: E731
    released, inside = close(across), close(within)
    repeated = (same & ~np.eye(len(same), dtype=bool)).any(axis=1)
    return cuts, released, {"released case": (int(released.any(axis=1).sum()), len(same)),
                            "another participant": (int((inside & ~same).any(axis=1).sum()), len(same)),
                            "the same participant": (int((inside & same).any(axis=1).sum()), int(repeated.sum()))}


def describe(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {"n": len(v), **{f"p{q}": float(np.percentile(v, q)) for q in (0, 1, 5, 50, 95)}} if len(v) else {"n": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("cohort", "released", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--predicted", default="")
    args = parser.parse_args()
    c, r = pd.read_csv(args.cohort), pd.read_csv(args.released)
    out, result = pathlib.Path(args.out), {"cohort_examinations": len(c), "released_examinations": len(r)}
    distances, same_ct = [], []
    for label, names in (("all structures", OF.STRUCTURES), ("bones", OF.BONES)):
        across = matrix(c, r, names)
        within = matrix(c, c, names)
        np.fill_diagonal(within, np.nan)
        distances.append((across, within))
        person = c.participant.to_numpy()
        same = np.equal.outer(person, person)
        upper = np.triu(np.ones_like(same), 1)
        nearest = np.where(np.isfinite(across).any(axis=1), np.nanmin(np.where(np.isfinite(across), across, np.inf), axis=1), np.nan)
        others = np.where(same, np.inf, np.where(np.isfinite(within), within, np.inf)).min(axis=1)
        block = {"pairs_compared": int(np.isfinite(across).sum()), "examinations_compared": int(np.isfinite(nearest).sum()),
                 "nearest_released": describe(nearest),
                 "nearest_other_participant": describe(np.where(np.isfinite(others), others, np.nan)),
                 "same_participant": describe(within[same & upper])}
        if args.predicted:
            records = [json.loads(line) for f in sorted(pathlib.Path(args.predicted).glob("*.jsonl")) for line in open(f)]
            p = pd.DataFrame([{"case": x["case"], **x["volumes"]} for x in records if x["status"] == "ok"]).set_index("case").astype(float)
            q = r.set_index("case").loc[p.index]
            diagonal = np.diag(matrix(p.reset_index(), q.reset_index(), names))
            block["same_ct"] = describe(diagonal)
            same_ct.append(diagonal)
        result[label] = block
    cuts, released, counts = candidates([a for a, _ in distances], [w for _, w in distances], same)
    if same_ct:
        counts["the same CT"] = (int(((same_ct[0] <= cuts[0]) & (same_ct[1] <= cuts[1])).sum()), len(same_ct[0]))
    i, j = np.where(released)
    pd.DataFrame({"cohort": c.cohort.to_numpy()[i], "case": c.case.to_numpy()[i], "released": r.case.to_numpy()[j], "all_structures": distances[0][0][i, j],
                  "bones": distances[1][0][i, j]}).sort_values("bones").to_csv(out / "overlap_candidates.csv", index=False)
    result["candidates"] = {"cuts": cuts, **counts}
    rows = [{"structures": "both", "quantity": f"examinations as close to {name} as repeated scans", "events": k, "n": n, "pct": 100 * k / n} for name, (k, n) in counts.items()]
    for label in ("all structures", "bones"):
        block = result[label]
        for quantity in ("nearest_released", "nearest_other_participant", "same_participant", "same_ct"):
            v = block.get(quantity) or {}
            if v.get("n"):
                rows.append({"structures": label, "quantity": quantity, "n": v["n"], "lowest": v["p0"], "median": v["p50"], "p5": v["p5"], "p95": v["p95"]})
    pd.DataFrame(rows).to_csv(out / "overlap.csv", index=False, float_format="%.6g")
    (out / "overlap.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
