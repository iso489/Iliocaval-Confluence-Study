# label_continuity: do labels that belong together meet?

Segmentation models divide continuous anatomy into separate labels. A vein becomes two labels where it joins a larger one, and the digestive tract becomes a chain of organs. Overlap scores do not show whether these labels meet. Where they do not, a centerline cannot pass, and where they barely touch, the diameter of the mask can look like a stenosis.

`label_continuity.py` checks this from the mask alone. It needs no CT and no reference standard. It works on one mask, on a set of predictions, or on the annotations of a training set.

## Install

Python 3.9 or later with `numpy`, `scipy`, `nibabel`, and, for the diameters, `scikit-image`:

```bash
pip install numpy scipy nibabel scikit-image
```

The program is one file and needs nothing else from this repository.

## Use

```bash
python label_continuity.py case_1.nii.gz case_2.nii.gz --out report.csv --workers 4
```

A mask is a NIfTI label map with one number per structure, or a folder with one binary file per structure (`NAME.nii.gz`). Without further options, the program checks the 21 pairs of labels of the `total` task of TotalSegmentator, version 2, that divide one vessel, one tract, or one organ.

The report has one row for each mask and pair. A summary for the whole collection is printed at the end: for each pair, how many masks hold both labels, in how many they are apart, with a 95% confidence interval (Wilson), how many of the gaps lie near the end of the scan, and how many masks are flagged.

| Column | Meaning |
|---|---|
| `status` | `joined`, `apart`, `absent` (one of the two labels has no voxel), or `failed` (the mask could not be read, for the reason given in `note`) |
| `direct` | whether the two labels are joined without a third label |
| `gap_mm` | the smallest distance that has to be spanned to join the two labels, or 0 when they are joined |
| `end_mm` | the distance from the gap to the end of the scan |
| `smallest_mm`, `farther_mm` | for the iliac vessels, the smallest diameter at the junction and the diameter farther along |
| `narrowing_pct` | the reduction of the first from the second, in percent |
| `change_mm` | the distance, along the path, from the narrowest point to the nearest change of label |
| `flag` | `review` when the labels are apart, or when a narrowing above 50% lies within 3 mm of a change of label |

## How to read a flag

- A flag asks for a look at the image. It does not tell an artifact from a true stenosis.
- A mask without a flag is not shown to be correct.
- A gap within a few millimeters of the end of the scan can be the end of the scan. See `end_mm`.
- Check the grid on which the network predicts. When a prediction is written back to a CT with thicker planes, some gaps disappear although nothing was repaired. For TotalSegmentator, resample the CT to 1.5-mm voxels first, or save the labels before they are resampled.

## Other models and other pairs

Give the numbers of the labels and the pairs in two small JSON files:

```json
{"portal_vein": 1, "splenic_vein": 2}
```

```json
[{"first": "portal_vein", "second": "splenic_vein", "through": [], "diameter": false}]
```

```bash
python label_continuity.py mask.nii.gz --labels labels.json --pairs pairs.json
```

The 21 pairs of the `total` task are in `pairs_totalsegmentator.json`, in the same format, for use with other programs or as a template.

`through` lists labels that may also carry the path, such as the opposite iliac vein at the iliocaval confluence. Set `diameter` to `true` only for a trunk that lies above its branch, as at the iliac junctions. The path is measured along the long axis of the body.

## Tests

```bash
python -m pytest Code/label_continuity/test_label_continuity.py
```

The tests use synthetic vessels. Some of them compare the program with the code of the analysis. These need the rest of the repository.
