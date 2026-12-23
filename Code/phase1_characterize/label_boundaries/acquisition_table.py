#!/usr/bin/env python3
"""Recorded acquisition details of the 1,899 examinations, one row each and a summary.

    python acquisition_table.py --metadata METADATA --saros acquisition_saros.csv --phases phases.csv --out DIR

SAROS: public DICOM headers. autoPET: the series descriptions, which name the phase ("p.v." portal venous,
"nativ" unenhanced, "art." arterial) and the reconstructed thickness in mm. AMOS: the published metadata,
which hold neither thickness nor phase. The estimated phase is that of phase_estimate.py.
"""
import argparse
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[3] / "Results/phase1_characterize"


def autopet_description(text):
    phase = "portal venous" if "p.v" in text else "unenhanced" if "nativ" in text else "arterial" if "art" in text else ""
    number = re.search(r"(?:p\.v\.|nativ|art\.)\s*(\d(?:\.\d)?)", text)
    return phase, float(number.group(1)) if number else np.nan


def saros_phase(row):
    text = f"{row.SeriesDescription} ".lower()
    if re.search(r"portal|p\.\s?ven|venous|\bven", text):
        return "venous"
    if re.search(r"arter", text):
        return "arterial"
    return ""


def years(value):
    """A DICOM age string in years ("063Y") as a number; missing when the unit is not years."""
    match = re.fullmatch(r"(\d{1,3})Y", str(value).strip())
    return float(match.group(1)) if match else np.nan


def header_age(value):
    """Age in years from a DICOM age string. Two adult cancer trials and one lung collection release ages of 0 to 7
    years, or in days and months, for adult examinations; these are effects of de-identification and count as not
    recorded, as does everything below 10 years."""
    age = years(value)
    return age if age >= 10 else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("metadata", "saros", "phases", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    meta = pathlib.Path(args.metadata)
    d = pd.read_csv(ROOT / "model_grid/paired_connectivity.csv")[["cohort", "case", "participant", "native_spacing_mm"]]
    pet = pd.read_csv(meta / "autoPET.csv")
    pet = pet[pet.Modality.eq("CT")].copy()
    pet["key"] = [re.sub(r"[^A-Za-z0-9_-]", "", "_".join(p.split("/")[2:4])).replace(" ", "") for p in pet["File Location"]]
    lookup = {re.sub(r"[^A-Za-z0-9]", "", k): i for i, k in zip(pet.index, pet.key)}
    amos = pd.read_csv(meta / "AMOS.csv").set_index("amos_id")
    saros = pd.read_csv(args.saros).set_index("case")
    rows = []
    for r in d.itertuples():
        out = {}
        if r.cohort == "autoPET":
            s = pet.loc[lookup[re.sub(r"[^A-Za-z0-9]", "", r.case)]]
            out["recorded_phase"], out["thickness_mm"] = autopet_description(s["Series Description"])
            out.update(manufacturer="Siemens", description=s["Series Description"], age=years(s.age), sex=s.sex)
        elif r.cohort == "SAROS":
            s = saros.loc[r.case]
            name = str(s.Manufacturer).upper()
            out.update(manufacturer=next((v for k, v in {"SIEMENS": "Siemens", "GE": "GE", "TOSHIBA": "Canon (Toshiba)", "PHILIPS": "Philips"}.items()
                                          if name.startswith(k)), "not recorded"),
                       model=s.ManufacturerModelName, thickness_mm=pd.to_numeric(s.SliceThickness, errors="coerce"), kernel=s.ConvolutionKernel,
                       kvp=pd.to_numeric(s.KVP, errors="coerce"), agent=s.ContrastBolusAgent, description=s.SeriesDescription,
                       recorded_phase=saros_phase(s), collection=s.tcia_collection,
                       age=header_age(s.PatientAge), sex=s.PatientSex)
        else:
            s = amos.loc[int(r.case.split("_")[1])]
            name = str(s.Manufacturer).upper()
            out.update(manufacturer=next((v for k, v in {"SIEMENS": "Siemens", "GE": "GE", "TOSHIBA": "Canon (Toshiba)", "PHILIPS": "Philips"}.items()
                                          if name.startswith(k)), "not recorded" if name in ("NAN", "") else str(s.Manufacturer)),
                       model=s["Manufacturer's Model Name"], age=years(s["Patient's Age"]), sex=s["Patient's Sex"])
        rows.append({**r._asdict(), **out})
    f = pd.DataFrame(rows).drop(columns="Index").merge(pd.read_csv(args.phases)[["cohort", "case", "seconds", "phase"]], on=["cohort", "case"], how="left")
    f = f.rename(columns={"phase": "estimated_phase", "seconds": "estimated_seconds", "native_spacing_mm": "interval_mm"})
    out = pathlib.Path(args.out)
    f.to_csv(out / "acquisition.csv", index=False)
    text = []
    for c, g in f.groupby("cohort"):
        for column in ("manufacturer", "recorded_phase", "estimated_phase"):
            for k, n in g[column].fillna("not recorded").replace("", "not recorded").value_counts().items():
                text.append({"cohort": c, "item": column, "value": k, "n": n, "of": len(g), "pct": 100 * n / len(g)})
        for column in ("interval_mm", "thickness_mm", "kvp"):
            v = g[column].dropna() if column in g else pd.Series(dtype=float)
            if len(v):
                text.append({"cohort": c, "item": column, "value": "median (IQR) [range]", "n": len(v), "of": len(g), "median": v.median(),
                             "q1": v.quantile(.25), "q3": v.quantile(.75), "min": v.min(), "max": v.max()})
        thin = g[g.interval_mm <= 1.501]
        text.append({"cohort": c, "item": "interval <=1.5 mm", "value": "thickness recorded", "n": thin.thickness_mm.notna().sum(), "of": len(thin)})
        text.append({"cohort": c, "item": "interval <=1.5 mm", "value": "thickness <=1.5 mm", "n": (thin.thickness_mm <= 1.501).sum(), "of": len(thin)})
    pd.DataFrame(text).to_csv(out / "acquisition_summary.csv", index=False, float_format="%.6g")
    print(pd.crosstab([f.cohort, f.recorded_phase.fillna("")], f.estimated_phase.fillna("missing")).to_string())
    p = f[f.cohort.eq("autoPET")]
    print(pd.crosstab(p.thickness_mm.fillna(-1), p.interval_mm.round(2)).to_string())
    s = f[f.cohort.eq("SAROS") & (f.interval_mm <= 1.501)]
    print("SAROS thin", s.thickness_mm.value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
