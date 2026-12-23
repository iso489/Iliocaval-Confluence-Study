"""gap_origin.py: what the annotation holds at the gap of the network, and what the CT holds at the gap of the annotation."""
import gzip
import importlib.util
import io
import json
import pathlib
import sys
import tarfile
import zipfile

import nibabel as nib
import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("gap_origin", HERE / "gap_origin.py")
GO = importlib.util.module_from_spec(_spec)
sys.modules["gap_origin"] = GO
sys.path.append(str(HERE))                                                    # its worker processes import it by name
_spec.loader.exec_module(GO)

SHAPE, STEP = (60, 60, 60), 1.5


def vein(holes=()):
    """A straight vessel of 9 x 9 voxels: the trunk above plane 30, the branch below; `holes` are planes without a label."""
    truth = {n: np.zeros(SHAPE, bool) for n in GO.VESSELS}
    truth["inferior_vena_cava"][26:35, 26:35, 30:55] = True
    truth["iliac_vena_left"][26:35, 26:35, 5:30] = True
    for name in ("inferior_vena_cava", "iliac_vena_left"):
        truth[name][:, :, list(holes)] = False
    return truth


def files(tmp_path, annotation, prediction, flip=True):
    """The archive of the released CTs and the tar file of the predictions. The CT is stored in another orientation than the prediction."""
    affine = np.diag([STEP, STEP, STEP, 1.0])
    ct = np.full(SHAPE, 60, np.int16)
    ct[26:35, 26:35, 5:55] = 160                                                 # blood, without a gap
    turned = affine.copy()
    if flip:
        turned[0, 0], turned[0, 3] = -STEP, STEP * (SHAPE[0] - 1)
    store = (lambda x: x[::-1]) if flip else (lambda x: x)

    def packed(data, where):
        return gzip.compress(nib.Nifti1Image(np.ascontiguousarray(data), where).to_bytes())
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as archive:
        archive.writestr("s0001/ct.nii.gz", packed(store(ct), turned))
        for name in GO.VESSELS:
            archive.writestr(f"s0001/segmentations/{name}.nii.gz", packed(store(annotation[name]).astype(np.uint8), turned))
        for name in GO.MUSCLES:
            block = np.zeros(SHAPE, np.uint8)
            block[5:12, 5:12, 5:50] = 1
            archive.writestr(f"s0001/segmentations/{name}.nii.gz", packed(store(block), turned))
    labels = np.zeros(SHAPE, np.uint8)
    for name in GO.VESSELS:
        labels[prediction[name]] = GO.GV.CARDIAC.index(name) + 1
    data = packed(labels, affine)
    (tmp_path / "p").mkdir()
    with tarfile.open(tmp_path / "p" / "released_000of001.tar", "w") as tar:
        info = tarfile.TarInfo("released/released/s0001.nii.gz")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    assert GO.main(["--released-zip", str(tmp_path / "z.zip"), "--predictions", str(tmp_path / "p"), "--out", str(tmp_path / "o.jsonl")]) == 0
    return json.loads((tmp_path / "o.jsonl").read_text())


@pytest.mark.parametrize("flip", [False, True])
def test_a_repeated_gap_is_empty_in_the_annotation_and_holds_blood(tmp_path, flip):
    record = files(tmp_path, vein((28, 29, 30, 31)), vein((29, 30)), flip)
    left = record["junctions"]["left iliac vein"]
    assert not left["annotation"]["joined"] and not left["prediction"]["joined"]
    assert left["annotation"]["gap_mm"] == pytest.approx(6.0) and left["prediction"]["gap_mm"] == pytest.approx(3.0)
    assert left["prediction"]["gap"]["n"] > 0 and left["prediction"]["gap"]["unlabeled"] == left["prediction"]["gap"]["n"]
    assert 0 < left["annotation"]["gap"]["vessel"] < left["annotation"]["gap"]["n"]        # the network filled half of it
    assert left["annotation"]["hu"]["gap"] == 160 and left["annotation"]["core_hu"] == [160, 160]
    assert left["annotation"]["hu"]["beside"][:2] == [60, 60] and record["muscle_hu"] == 60
    assert left["annotation"]["trunk_z"][0] == pytest.approx(32 * STEP) and left["annotation"]["branch_z"][1] == pytest.approx(27 * STEP)


def test_a_gap_of_the_network_alone_is_vessel_in_the_annotation(tmp_path):
    left = files(tmp_path, vein(), vein((29, 30)))["junctions"]["left iliac vein"]
    assert left["annotation"]["joined"] and "gap" not in left["annotation"]
    assert left["prediction"]["gap"]["vessel"] == left["prediction"]["gap"]["n"] > 0


def test_an_absent_label_is_reported(tmp_path):
    record = files(tmp_path, vein(), vein(range(0, 30)))
    assert record["junctions"]["left iliac vein"] == {"state": "a label is absent", "absent": {"annotation": [False, False], "prediction": [False, True]}}
    assert record["junctions"]["left iliac artery"]["state"] == "a label is absent"
