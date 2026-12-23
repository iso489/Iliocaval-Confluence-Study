#!/usr/bin/env python3
"""Does a network reproduce a gap because its training labels contain one?

    python label_experiment.py select   --annotations local.jsonl --meta meta.csv --out cases.json
    python label_experiment.py sample   --examinations EX.csv.gz --out sample.json                   (100 participants of each cohort)
    python label_experiment.py prepare  --released-zip ZIP --cases cases.json --raw nnUNet_raw --held-out DIR --log cuts.jsonl
    python label_experiment.py plan     [--workers N]                                                (one nnU-Net plan for all networks)
    python label_experiment.py train    --arm vein [--epochs 250] [--seed N] [--minutes 45]
    python label_experiment.py evaluate --cases cases.json --held-out DIR --out OUT.jsonl            (the held-out CTs)
    python label_experiment.py evaluate --manifest sample.json --out OUT.jsonl [--shard I --shards N]  (CTs of the cohorts)
    python label_experiment.py collect  --manifest sample.json --grid-root DIR --out OUT.jsonl       (TotalSegmentator in the same CTs)
    python label_experiment.py diameters --predictions OUT.predictions.tar [more] --out DIAMETERS.jsonl

`evaluate` also keeps the labels that every network predicted, in OUT.predictions.tar, and continues where a stopped run ended.
`collect` keeps the labels of TotalSegmentator on its inference grid in the same form, as the network "total".
`diameters` measures the left iliac vein and the left iliac artery on those labels, with the code of the main measurement.
The entries of the sample need the path of the CT (`ct_path`) before `evaluate` can read them. The first training used the
default seed, and the second `--seed 2027`.

Four networks learn from the same CTs of the released dataset, with the same plan and the same training schedule. Every CT
has labels that are joined at the iliocaval and at the aortoiliac junctions. The arms differ only in voxels that are deleted
from the training labels at a junction: the end of the trunk label, up to three voxels (4.5 mm) from its branches:

intact     no change
vein       a cut between the inferior vena cava and both iliac veins, in every training case
others     a cut between the aorta and both iliac arteries, and one between the esophagus and the stomach, in every case
half       the cut of `vein` in one random half of the cases and the cuts of `others` in the other half

Nothing is added to a label and no gap is repaired. If the network learns the gap from its labels, the gap must appear where
the labels were cut and nowhere else.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import importlib.util
import io
import json
import os
import pathlib
import random
import shutil
import tarfile
import tempfile
import time
import traceback
import zipfile

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("structure_junctions", HERE / "structure_junctions.py")
SJ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SJ)
EM2 = SJ.EM2

LABELS = ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right", "aorta", "iliac_artery_left", "iliac_artery_right", "esophagus", "stomach")
INDEX = {name: k for k, name in enumerate(LABELS, 1)}
CUTS = {"vein": (("inferior_vena_cava", ("iliac_vena_left", "iliac_vena_right")),),
        "others": (("aorta", ("iliac_artery_left", "iliac_artery_right")), ("esophagus", ("stomach",)))}
ARMS = {"intact": 701, "vein": 702, "others": 703, "half": 704}
PAIRS = tuple(pair for pair in SJ.ALL if set(pair) <= set(LABELS))
SEED, HELD_OUT = 20261222, 50
CUBE = np.ones((3, 3, 3), bool)


def select(annotations, meta):
    """The cases whose four iliac junctions are joined, and the CTs that no network of this experiment learns from."""
    split = {r["image_id"]: r["split"] for r in csv.DictReader(open(meta, encoding="utf-8-sig"), delimiter=";")}
    joined = []
    for line in open(annotations):
        r = json.loads(line)
        if r["class26"] in ("direct", "right_iliac_mediated") and all(
                r["junctions"][j].get("linked") for j in ("ivc_rciv", "aorta_iliac_artery_left", "aorta_iliac_artery_right")):
            joined.append(r["case"])
    draw = random.Random(SEED)
    held = [c for c in sorted(joined) if split[c] != "train"]
    held += draw.sample([c for c in sorted(joined) if split[c] == "train"], HELD_OUT - len(held))
    train = [c for c in sorted(joined) if c not in held]
    order = draw.sample(train, len(train))
    return {"held_out": sorted(held), "train": train, "half_vein": sorted(order[: len(order) // 2]), "half_others": sorted(order[len(order) // 2:])}


def sample(examinations, size=100):
    """A fixed random sample of the cohorts: `size` participants of each, with one examination per participant."""
    with (gzip.open if str(examinations).endswith(".gz") else open)(examinations, "rt", encoding="utf-8", newline="") as stream:
        cases = {}
        for r in csv.DictReader(stream):
            cases.setdefault(r["cohort"], {}).setdefault(r["participant"], []).append(r["case"])
    draw, out = random.Random(SEED), []
    for cohort in sorted(cases):
        for person in draw.sample(sorted(cases[cohort]), size):
            out.append({"cohort": cohort, "case": draw.choice(sorted(cases[cohort][person])), "participant": person})
    draw.shuffle(out)
    return out


def cut(volume, first, others):
    """Deletes the voxels of the first label that lie within three voxels of the others, so at least 4.5 mm stay empty."""
    a, b = volume == INDEX[first], np.isin(volume, [INDEX[name] for name in others])
    out = volume.copy()
    if a.any() and b.any():
        near = np.argwhere(a & ndi.binary_dilation(b, CUBE, iterations=3))
        out[tuple(near.T)] = 0
    return out


def cut_size(volume, spacing):
    """What a cut takes away at each junction: its volume, the volume of the whole label, and the area of the faces that touched before."""
    out, voxel = {}, float(np.prod(spacing))
    for pairs in CUTS.values():
        for first, others in pairs:
            a, b = volume == INDEX[first], np.isin(volume, [INDEX[name] for name in others])
            gone = cut(volume, first, others) != volume
            faces = 0.0
            for axis in range(3):
                x, y = [slice(None)] * 3, [slice(None)] * 3
                x[axis], y[axis] = slice(1, None), slice(None, -1)
                x, y = tuple(x), tuple(y)
                faces += float(((a[x] & b[y]) | (b[x] & a[y])).sum()) * voxel / spacing[axis]
            out[first] = {"removed_mm3": float(gone.sum()) * voxel, "label_mm3": float(a.sum()) * voxel, "contact_mm2": faces}
    return out


def measure(volume, spacing):
    out = {SJ.key(pair): SJ.junction(volume, INDEX[pair[0]], INDEX[pair[1]], spacing) for pair in PAIRS}
    masks = tuple(volume == INDEX[name] for name in EM2.VEINS)
    out["class26"] = EM2.MCG.classify_topology(masks)["class26"] if masks[0].any() and masks[1].any() else "nonmeasurable"
    return out


def arm_labels(volume, case, cases, arms=tuple(ARMS)):
    """The label map of one training case in every arm."""
    kinds = {"intact": (), "vein": ("vein",), "others": ("others",), "half": ("vein",) if case in cases["half_vein"] else ("others",)}
    out = {}
    for arm in arms:
        out[arm] = volume
        for kind in kinds[arm]:
            for first, others in CUTS[kind]:
                out[arm] = cut(out[arm], first, others)
    return out


def read_case(archive, case):
    prefix, volume = f"{case}/", None
    ct = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(f"{prefix}ct.nii.gz")))
    for name in LABELS:
        mask = np.asanyarray(nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(f"{prefix}segmentations/{name}.nii.gz"))).dataobj) > 0
        volume = np.zeros(mask.shape, np.uint8) if volume is None else volume
        volume[mask] = INDEX[name]
    if volume.shape != ct.shape:
        raise ValueError(f"{case}: the CT and its labels do not share a grid")
    return ct, volume


def prepare_case(task):
    path, case, cases, raw, held, arms = task
    with zipfile.ZipFile(path) as archive:
        ct, volume = read_case(archive, case)
    spacing = tuple(float(x) for x in ct.header.get_zooms()[:3])
    record = {"case": case, "role": "held out" if case in cases["held_out"] else "training", "released": measure(volume, spacing)}
    save = lambda array, where: nib.save(nib.Nifti1Image(array, ct.affine), str(where))   # noqa: E731
    if case in cases["held_out"]:
        nib.save(ct, str(held / f"{case}_ct.nii.gz"))
        save(volume, held / f"{case}_label.nii.gz")
        return record
    maps = arm_labels(volume, case, cases, arms)
    record["cut_size"] = cut_size(volume, spacing)
    first = raw / f"Dataset{ARMS['intact']}_intact" / "imagesTr" / f"{case}_0000.nii.gz"
    nib.save(ct, str(first))
    for arm, labels in maps.items():
        folder = raw / f"Dataset{ARMS[arm]}_{arm}"
        save(labels, folder / "labelsTr" / f"{case}.nii.gz")
        if arm != "intact":
            os.symlink(first, folder / "imagesTr" / first.name)
            record[arm] = {**measure(labels, spacing), "deleted": int((labels != volume).sum())}
    return record


def prepare(args):
    from concurrent.futures import ProcessPoolExecutor
    cases, raw, held = json.load(open(args.cases)), pathlib.Path(args.raw), pathlib.Path(args.held_out)
    held.mkdir(parents=True, exist_ok=True)
    arms = tuple(args.arms or ARMS)
    for arm, number in ((arm, ARMS[arm]) for arm in arms):
        for part in ("imagesTr", "labelsTr"):
            (raw / f"Dataset{number}_{arm}" / part).mkdir(parents=True, exist_ok=True)
        (raw / f"Dataset{number}_{arm}" / "dataset.json").write_text(json.dumps(
            {"channel_names": {"0": "CT"}, "labels": {"background": 0, **INDEX}, "numTraining": len(cases["train"]), "file_ending": ".nii.gz"}))
    tasks = [(args.released_zip, c, cases, raw, held, arms) for c in cases["train"] + cases["held_out"]]
    with open(args.log, "w") as stream, ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(prepare_case, tasks):
            stream.write(json.dumps(record) + "\n")
    print(f"prepared {len(tasks)} cases")


def plan(args):
    """One plan and one normalization, derived from the joined labels, and the preprocessed training sets of all networks."""
    from nnunetv2.experiment_planning.plan_and_preprocess_api import extract_fingerprints, plan_experiments, preprocess
    raw, pre = pathlib.Path(os.environ["nnUNet_raw"]), pathlib.Path(os.environ["nnUNet_preprocessed"])
    first = pre / f"Dataset{ARMS['intact']}_intact"
    extract_fingerprints([ARMS["intact"]], num_processes=args.workers, check_dataset_integrity=True)
    plan_experiments([ARMS["intact"]])
    made = json.loads((first / "nnUNetPlans.json").read_text())
    for arm, number in ARMS.items():
        folder = pre / f"Dataset{number}_{arm}"
        if folder != first:
            folder.mkdir(exist_ok=True)
            (folder / "nnUNetPlans.json").write_text(json.dumps({**made, "dataset_name": folder.name}))
            shutil.copy(first / "dataset_fingerprint.json", folder)
            shutil.copy(raw / folder.name / "dataset.json", folder)
    for number in ARMS.values():
        preprocess([number], "nnUNetPlans", ("3d_fullres",), (args.workers,))


def stop_in_time(trainer, minutes, clock=time.time, leave=os._exit):
    """Saves and ends the job after the epoch in which its time is used up, so that no checkpoint is cut off while it is written."""
    end, began = trainer.on_epoch_end, clock()

    def on_epoch_end():
        late = clock() - began > 60 * minutes
        if late:
            trainer.save_every = 1                   # nnU-Net then saves this epoch by itself, with the right epoch number
        end()
        if late and trainer.current_epoch < trainer.num_epochs:
            print(f"time is up: saved after {trainer.current_epoch} of {trainer.num_epochs} epochs", flush=True)
            leave(0)
    trainer.on_epoch_end = on_epoch_end


def train(args):
    import torch
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint
    trainer = get_trainer_from_args(str(ARMS[args.arm]), "3d_fullres", "all", "nnUNetTrainerNoMirroring", "nnUNetPlans", device=torch.device("cuda"))
    trainer.num_epochs, trainer.save_every = args.epochs, 5
    if (pathlib.Path(trainer.output_folder) / "checkpoint_final.pth").exists():
        print("this network is finished")
        return
    torch.manual_seed(args.seed)                                      # the four arms start from the same weights
    np.random.seed(args.seed)
    maybe_load_checkpoint(trainer, True, False)
    trainer.num_epochs = args.epochs
    print(f"seed {args.seed}, starts at epoch {trainer.current_epoch} of {trainer.num_epochs}", flush=True)
    if args.minutes:
        stop_in_time(trainer, args.minutes)
    trainer.run_training()


def predictors(arms=tuple(ARMS), epochs_folder="nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres"):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    out = {}
    for arm, number in ((arm, ARMS[arm]) for arm in arms):
        p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True, device=torch.device("cuda"),
                            verbose=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(str(pathlib.Path(os.environ["nnUNet_results"]) / f"Dataset{number}_{arm}" / epochs_folder), ("all",),
                                               checkpoint_name="checkpoint_final.pth")
        out[arm] = p
    return out


def predict(predictor, path):
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIO      # the reader of the training sets: SimpleITK refuses the rotated grids
    image, properties = NibabelIO().read_images([str(path)])
    return predictor.predict_single_npy_array(image, properties, None, None, False).transpose(2, 1, 0).astype(np.uint8)


def dice(a, b):
    return {name: float(2 * ((a == k) & (b == k)).sum() / total) if (total := int((a == k).sum() + (b == k).sum())) else None for name, k in INDEX.items()}


def kept(out, arms=tuple(ARMS)):
    """The finished cases of a run that was stopped, as lines, and its archive reduced to these cases; both are open for more."""
    lines, archive, done, found = pathlib.Path(out + ".partial"), pathlib.Path(predictions_of(out) + ".partial"), {}, {}
    if lines.exists() and archive.exists():
        for line in lines.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:      # the line that was being written
                continue
            if record["status"] == "ok":
                done[record["cohort"], record["case"]] = line
        try:
            with tarfile.open(archive) as tar:
                for member in tar:
                    data = tar.extractfile(member).read()
                    if len(data) == member.size:
                        found[member.name] = data
        except tarfile.ReadError:             # the file that was being written
            pass
        done = {key: line for key, line in done.items() if all(member_name(*key, arm) in found for arm in arms)}
    stream, tar = open(str(lines) + ".new", "w"), tarfile.open(str(archive) + ".new", "w")
    for key, line in done.items():
        for arm in arms:
            add_member(tar, member_name(*key, arm), found[member_name(*key, arm)])
        stream.write(line + "\n")
    stream.flush()
    tar.fileobj.flush()
    os.replace(str(archive) + ".new", archive)
    os.replace(str(lines) + ".new", lines)
    return done, stream, tar


def predictions_of(out):
    return str(pathlib.Path(out).with_suffix("")) + ".predictions.tar"


def member_name(cohort, case, arm):
    return f"{cohort}/{case}/{arm}.npz"


def add_member(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def packed_labels(volume, affine):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, volume=volume.astype(np.uint8), affine=np.asarray(affine, float))
    return buffer.getvalue()


def collect_case(task):
    root, row = task
    folder = pathlib.Path(root) / row["cohort"] / row["case"]
    index, image = EM2.total_index(folder), nib.load(str(folder / "internal_multilabel.nii.gz"))
    volume = np.asanyarray(image.dataobj)
    out = np.zeros(volume.shape, np.uint8)
    for name, k in INDEX.items():
        out[volume == index[name]] = k
    return member_name(row["cohort"], row["case"], "total"), packed_labels(out, image.affine)


def collect(args):
    rows, target = json.load(open(args.manifest)), predictions_of(args.out)
    with tarfile.open(target + ".partial", "w") as tar:
        for row in rows:
            add_member(tar, *collect_case((args.grid_root, row)))
    os.replace(target + ".partial", target)
    print(f"collected {len(rows)} examinations")


def diameter(volume, affine, names):
    """The apparent narrowing of one vessel (trunk, branch, other branch), measured as in the main analysis on the inference grid."""
    AC, affine = _shared("arterial_control"), _shared("second_reference").square(affine)   # the grid without the rounding of its header
    codes, spacing = [INDEX[n] for n in names], EM2.GC.spacing_from_affine(affine)
    if not (volume == codes[0]).any() or not (volume == codes[1]).any():
        return {"state": "nonmeasurable"}
    box = EM2.bbox(np.isin(volume, codes), spacing, 25.0)
    vol, aff = volume[box], EM2.crop_affine(affine, box)
    masks = tuple(vol == c for c in codes)
    a, b = EM2.GC.dominant_components(masks[0], masks[1])
    renamed = dict(zip(EM2.VEINS, codes))
    route, path = EM2.centerline(masks[0] | masks[1] | masks[2], a, b, vol, renamed, aff, spacing)
    out = {"state": "path" if path is not None else "no path", "class26": EM2.MCG.classify_topology(masks)["class26"]}
    if path is not None:
        route["profile"] = EM2.diameter_profile(path, masks[0] | masks[1] | masks[2], vol, renamed, aff)
        out.update(AC.BT.narrowing(route))
    return out


def _shared(name):
    if name not in _cache:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        _cache[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_cache[name])
    return _cache[name]


_cache = {}
VESSELS = {"left_vein": ("inferior_vena_cava", "iliac_vena_left", "iliac_vena_right"), "left_artery": ("aorta", "iliac_artery_left", "iliac_artery_right")}


def diameters_of(task):
    name, data = task
    cohort, case, arm = name[:-4].split("/")
    record = {"cohort": cohort, "case": case, "arm": arm}
    try:
        with np.load(io.BytesIO(data)) as content:
            volume, affine = content["volume"], content["affine"]
        record.update({vessel: diameter(volume, affine, names) for vessel, names in VESSELS.items()}, status="ok")
    except Exception as error:   # kept by case and counted; never hidden
        record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    return record


def members(paths):
    for path in paths:
        with tarfile.open(path) as tar:
            for member in tar:
                yield member.name, tar.extractfile(member).read()


def diameters(args):
    from concurrent.futures import ProcessPoolExecutor
    n = failed = 0
    with open(args.out + ".partial", "w") as stream, (ProcessPoolExecutor(args.workers) if args.workers > 1 else contextlib.nullcontext()) as pool:
        for record in (pool.map if pool else map)(diameters_of, members(args.predictions)):
            n, failed = n + 1, failed + (record["status"] != "ok")
            stream.write(json.dumps(record) + "\n")
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {n} predictions, {failed} failed")
    return 0 if not failed else 1


def evaluate(args):
    if args.manifest:
        from totalsegmentator.resampling import change_spacing
        rows = json.load(open(args.manifest))
    else:
        rows = [{"cohort": "released", "case": c, "participant": c} for c in json.load(open(args.cases))["held_out"]]
    rows, networks, failed = rows[args.shard::args.shards], predictors(args.arms) if args.arms else predictors(), 0
    done, stream, tar = kept(args.out, tuple(networks))
    with stream, tar, tempfile.TemporaryDirectory() as folder:
        for row in rows:
            if (row["cohort"], row["case"]) in done:
                continue
            started, record = time.time(), {k: row[k] for k in ("cohort", "case", "participant")}
            try:
                truth = None
                if args.manifest:
                    path = pathlib.Path(folder) / "ct_0000.nii.gz"
                    ct = change_spacing(nib.as_closest_canonical(nib.load(row["ct_path"])), 1.5, order=3, dtype=np.int32, nr_cpus=2)
                    nib.save(ct, str(path))
                else:
                    path = pathlib.Path(args.held_out) / f"{row['case']}_ct.nii.gz"
                    truth = np.asanyarray(nib.load(str(pathlib.Path(args.held_out) / f"{row['case']}_label.nii.gz")).dataobj)
                spacing, files = tuple(float(x) for x in nib.load(str(path)).header.get_zooms()[:3]), {}
                for arm, network in networks.items():
                    volume = predict(network, path)
                    files[arm] = packed_labels(volume, nib.load(str(path)).affine)
                    record[arm] = measure(volume, spacing)
                    if truth is not None:
                        record[arm]["dice"] = dice(volume, truth)
                for arm, data in files.items():
                    add_member(tar, member_name(row["cohort"], row["case"], arm), data)
                tar.fileobj.flush()
                record["status"] = "ok"
            except Exception as error:   # kept by case and counted; never hidden
                failed += 1
                record.update(status="failed", error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
            record["seconds"] = round(time.time() - started, 1)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    written = [json.loads(line) for line in open(args.out + ".partial")]       # another run may have written to the same place
    if sorted((r["cohort"], r["case"]) for r in written) != sorted((r["cohort"], r["case"]) for r in rows):
        raise RuntimeError(f"{len(written)} records for {len(rows)} examinations: nothing is published")
    os.replace(predictions_of(args.out) + ".partial", predictions_of(args.out))
    os.replace(args.out + ".partial", args.out)
    print(f"finished: {len(rows)} examinations, {len(done)} from an earlier run, {failed} failed")
    return 0 if not failed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("select", "sample", "prepare", "plan", "train", "evaluate", "collect", "diameters"))
    parser.add_argument("--predictions", nargs="+")
    for name in ("annotations", "meta", "examinations", "grid-root", "out", "released-zip", "cases", "raw", "held-out", "log", "manifest"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS))
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--minutes", type=float)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args(argv)
    if args.step == "select":
        cases = select(args.annotations, args.meta)
        pathlib.Path(args.out).write_text(json.dumps(cases, indent=0))
        print({k: len(v) for k, v in cases.items()})
        return 0
    if args.step == "sample":
        rows = sample(args.examinations)
        pathlib.Path(args.out).write_text(json.dumps(rows, indent=0))
        print(f"sampled {len(rows)} examinations")
        return 0
    return {"prepare": prepare, "plan": plan, "train": train, "evaluate": evaluate, "collect": collect, "diameters": diameters}[args.step](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
