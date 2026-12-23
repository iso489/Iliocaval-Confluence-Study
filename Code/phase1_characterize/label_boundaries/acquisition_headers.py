#!/usr/bin/env python3
"""Acquisition fields of the SAROS examinations from public DICOM headers.

    python acquisition_headers.py --saros SAROS.csv --out acquisition_saros.csv [--threads 4]

For each series listed in the public SAROS table, the first 32 kB of its middle image are read from the
public archive (The Cancer Imaging Archive, NBIA web service) and parsed in memory up to the pixel data. No
image is stored. Only acquisition fields are kept: no dates, times or identifiers beyond the public case name.
Rows already in the output are not requested again.
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pydicom

BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
FIELDS = ("Manufacturer", "ManufacturerModelName", "SliceThickness", "SpacingBetweenSlices", "ConvolutionKernel",
          "KVP", "ContrastBolusAgent", "ContrastBolusRoute", "ContrastBolusVolume", "SeriesDescription",
          "StudyDescription", "ProtocolName", "BodyPartExamined", "PatientAge", "PatientSex", "ScanOptions",
          "PixelSpacing", "ImageType")


def get(path, **query):
    url = f"{BASE}/{path}?{urllib.parse.urlencode(query)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as stream:
                return stream.read(32000) if path == "getSingleImage" else stream.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def header(row):
    out = {"case": row["id"], "tcia_collection": row["tcia_collection"]}
    try:
        uids = json.loads(get("getSOPInstanceUIDs", SeriesInstanceUID=row["tcia_series_instance_uid"], format="json"))
        out["n_images"] = len(uids)
        raw = get("getSingleImage", SeriesInstanceUID=row["tcia_series_instance_uid"],
                  SOPInstanceUID=uids[len(uids) // 2]["SOPInstanceUID"])
        data = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True, force=True)
        for name in FIELDS:
            value = getattr(data, name, None)
            out[name] = None if value is None else str(value)
        out["status"] = "ok"
    except Exception as error:   # kept by case, counted at the end
        out["status"] = f"{type(error).__name__}: {error}"[:200]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saros", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    table = pd.read_csv(args.saros)
    out = pathlib.Path(args.out)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["case", "status"])
    done = done[done.status == "ok"]
    rows = [r for r in table.to_dict("records") if r["id"] not in set(done.case)]
    records = done.to_dict("records")
    with ThreadPoolExecutor(args.threads) as pool:
        for k, record in enumerate(pool.map(header, rows), 1):
            records.append(record)
            if k % 50 == 0 or k == len(rows):
                pd.DataFrame(records).sort_values("case").to_csv(out, index=False)
                print(k, len(rows), flush=True)
    result = pd.DataFrame(records)
    print("ok", int((result.status == "ok").sum()), "of", len(table))


if __name__ == "__main__":
    main()
