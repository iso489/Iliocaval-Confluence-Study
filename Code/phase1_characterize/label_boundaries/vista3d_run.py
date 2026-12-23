#!/usr/bin/env python3
"""A second segmentation model, VISTA3D, on the same examinations and with the same endpoint.

    python vista3d_run.py --manifest M --grid-root ROOT --weights VISTA3D-HF --out OUTDIR --shard I --shards N

Preprocessing and postprocessing follow the published pipeline (MONAI/VISTA3D-HF, bundle 0.5.7): bilinear
resampling to 1.5 mm, foreground crop with a 10-voxel margin, intensity scaling, 128-voxel windows with an
overlap of 0.3, class prompts, then linear interpolation of the class scores to the original grid and the
largest positive score per voxel. The label map is also taken on the 1.5-mm grid from the same scores.
VISTA3D was trained in part on the TotalSegmentator annotations and on AMOS, so it is not an independent model.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import io
import json
import os
import pathlib
import tarfile
import time
import traceback

import nibabel as nib
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gpu_variants", HERE / "gpu_variants.py")
GV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GV)

PROMPTS = {"aorta": 6, "inferior_vena_cava": 7, "iliac_artery_left": 58, "iliac_artery_right": 59,
           "iliac_vena_left": 60, "iliac_vena_right": 61}
METADATA_NAMES = {6: "aorta", 7: "inferior vena cava", 58: "left iliac artery", 59: "right iliac artery",
                  60: "left iliac vena", 61: "right iliac vena"}
INDEX = {name: k for k, name in enumerate(PROMPTS, 1)}


def full_index():
    """Names the model was not asked for get codes that never occur."""
    index = dict(INDEX)
    for names in GV.EM2.JUNCTIONS.values():
        for name in names:
            index.setdefault(name, 200 + len(index))
    return index


def load_network(folder, device):
    import monai.networks.nets
    from safetensors.torch import load_file
    config = json.loads((folder / "vista3d_pretrained_model/config.json").read_text())
    network = monai.networks.nets.vista3d132(encoder_embed_dim=config["encoder_embed_dim"], in_channels=config["input_channels"])
    state = load_file(str(folder / "vista3d_pretrained_model/model.safetensors"))
    network.load_state_dict({k.removeprefix("network."): v for k, v in state.items()}, strict=True)
    return network.to(device).eval()


def check_prompts(folder):
    names = json.loads((folder / "metadata.json").read_text())["network_data_format"]["outputs"]["pred"]["channel_def"]
    for code, name in METADATA_NAMES.items():
        if names[str(code)].lower() != name:
            raise ValueError(f"prompt {code} is {names[str(code)]!r}, expected {name!r}")


def preprocessing(device):
    from monai.transforms import (CastToTyped, Compose, CropForegroundd, EnsureChannelFirstd, EnsureTyped, LoadImaged,
                                  Orientationd, ScaleIntensityRanged, Spacingd)
    key = "image"
    return Compose([LoadImaged(keys=key, image_only=True), EnsureChannelFirstd(keys=key),
                    EnsureTyped(keys=key, device=device, track_meta=True),
                    Spacingd(keys=key, pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
                    CropForegroundd(keys=key, allow_smaller=True, margin=10, source_key=key),
                    ScaleIntensityRanged(keys=key, a_min=-963.8247715525971, a_max=1053.678477684517, b_min=0, b_max=1, clip=True),
                    Orientationd(keys=key, axcodes="RAS"), CastToTyped(keys=key, dtype=torch.float32)])


def to_labels(scores):
    """Largest positive score; zero where every score is at or below zero (VistaPostTransformd)."""
    best, which = scores.max(0)
    return torch.where(best > 0, which + 1, torch.zeros_like(which)).to(torch.uint8)


def native_labels(scores, model_affine, native_affine, shape, device):
    """Linear interpolation of the scores at the native voxel centres, one slab of planes at a time."""
    to_model = np.linalg.inv(model_affine) @ native_affine
    size = np.array(scores.shape[1:], float)
    out = np.zeros(shape, np.uint8)
    ij = torch.stack(torch.meshgrid(torch.arange(shape[0], device=device), torch.arange(shape[1], device=device), indexing="ij"), -1).float()
    matrix = torch.tensor(to_model, device=device, dtype=torch.float32)
    scale = torch.tensor(2.0 / np.maximum(size - 1, 1), device=device, dtype=torch.float32)
    for k in range(0, shape[2], 16):
        planes = torch.arange(k, min(k + 16, shape[2]), device=device).float()
        points = torch.cat([ij[None].expand(len(planes), -1, -1, -1), planes[:, None, None, None].expand(-1, *ij.shape[:2], 1)], -1)
        model = points @ matrix[:3, :3].T + matrix[:3, 3]
        grid = (model * scale - 1).flip(-1)[None]
        value = torch.nn.functional.grid_sample(scores[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
        out[:, :, k:k + len(planes)] = to_labels(value).permute(1, 2, 0).cpu().numpy()
    return out


def run_case(row, network, transform, device, index, tar, grid_root):
    from monai.inferers import SlidingWindowInfererAdapt
    data = transform({"image": row["ct_path"]})["image"]
    model_affine = np.asarray(data.affine.cpu(), float)
    prompts = torch.tensor(list(PROMPTS.values()), device=device)[:, None]
    with torch.no_grad(), torch.autocast("cuda"):
        scores = SlidingWindowInfererAdapt(roi_size=(128, 128, 128), overlap=0.3, sw_batch_size=1, with_coord=True,
                                           padding_mode="replicate")(
            data[None].as_tensor(), network, transpose=True, point_coords=None, point_labels=None, class_vector=prompts,
            prompt_class=prompts.clone(), prev_mask=None, labels=None, label_set=None)
    scores = scores.as_tensor() if hasattr(scores, "as_tensor") else scores
    scores = torch.nan_to_num(scores[:, 0] if scores.shape[0] == len(PROMPTS) else scores[0], nan=-1.0)
    inference = to_labels(scores).cpu().numpy()
    native_image = nib.load(row["ct_path"])
    native_affine = np.asarray(native_image.affine, float)
    native = native_labels(scores, model_affine, native_affine, native_image.shape[:3], device)
    record = {"inference": GV.light_measure(inference, index, model_affine), "input_grid": GV.light_measure(native, index, native_affine)}
    folder = pathlib.Path(grid_root) / row["cohort"] / row["case"]
    other = np.asanyarray(nib.load(folder / "native_multilabel.nii.gz").dataobj)
    names = {n: int(i) for i, n in json.loads((folder / "internal_labels.json").read_text())["total_class_map"].items()}
    record["dice_with_totalsegmentator"] = {n: GV.dice(other == names[n], native == index[n]) for n in PROMPTS}
    buffer = gzip.compress(nib.Nifti1Image(inference, model_affine).to_bytes(), 4)
    info = tarfile.TarInfo(f"vista3d/{row['cohort']}/{row['case']}.nii.gz")
    info.size = len(buffer)
    tar.addfile(info, io.BytesIO(buffer))
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("manifest", "grid-root", "weights", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    device, folder = torch.device("cuda:0"), pathlib.Path(args.weights)
    check_prompts(folder)
    network, transform, index = load_network(folder, device), preprocessing(device), full_index()
    rows = json.load(open(args.manifest))[args.shard::args.shards]
    rows = rows[:args.limit] if args.limit else rows
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"vista3d_{args.shard:03d}of{args.shards:03d}"
    failed = 0
    with open(out / f"{stem}.jsonl.partial", "w") as stream, tarfile.open(out / f"{stem}.tar.partial", "w") as tar:
        for k, row in enumerate(rows, 1):
            started = time.time()
            record = {"cohort": row["cohort"], "case": row["case"], "variant": "vista3d"}
            try:
                record.update(run_case(row, network, transform, device, index, tar, args.grid_root), status="ok")
            except Exception as error:   # kept by case and counted; never hidden
                failed += 1
                torch.cuda.empty_cache()
                record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
            record["seconds"] = round(time.time() - started, 1)
            record["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(k, len(rows), record["case"], record["status"], record["seconds"], record["peak_gb"],
                  record.get("inference", {}).get("class26"), record.get("input_grid", {}).get("class26"), record.get("error", ""), flush=True)
    for suffix in ("jsonl", "tar"):
        os.replace(out / f"{stem}.{suffix}.partial", out / f"{stem}.{suffix}")
    print(f"finished: {len(rows)} examinations, {failed} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
