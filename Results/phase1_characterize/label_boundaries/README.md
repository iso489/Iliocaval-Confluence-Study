# Result tables of the label-boundary analyses

These tables are written by the scripts in `Code/phase1_characterize/label_boundaries/`.

| Folder | Contents |
|---|---|
| `tables/` | The summary tables: every row is one quantity, with counts, percentages or medians, 95% confidence intervals (`lo`, `hi`), and P values where a test was made |
| `cases/` | Tables with one row per examination, or one row per examination and condition |
| `records/` | The measurements themselves, one JSON line per examination, compressed |

Examinations are named by the public case identifiers of their datasets. No images, masks, or source metadata are included. Age,
sex, scanner, and series descriptions of single participants are left out. The summary tables contain them only as totals.
`acquisition_table.py` rebuilds the per-examination table of these fields from the public sources.

## Common columns

| Column | Meaning |
|---|---|
| `events`, `n`, `pct`, `lo`, `hi` | number of examinations with the finding, number examined, percentage, and its 95% confidence interval |
| `median`, `q1`, `q3` | median and quartiles, in which case `lo` and `hi` belong to the median |
| `before`, `after`, `gained`, `lost`, `p` | a paired comparison: percentage before and after, examinations that gained or lost the finding, P value |
| `method` | how the interval was computed |
| `grid` | `native` is the grid of the CT, and `inference` is the 1.5-mm grid on which the network predicts |
| `direct`, `right_iliac_mediated`, `disconnected` | the three classes of the connection between the inferior vena cava and the left iliac vein |

## Summary tables

| File in `tables/` | Contents | Script |
|---|---|---|
| `main.csv` | the seven main comparisons, with adjusted P values | `analyse.py` |
| `gaps.csv`, `gap_sizes.csv` | the size of the gap on both grids | `analyse.py` |
| `junctions.csv` | other vascular junctions with the same test | `analyse.py` |
| `attenuation.csv`, `corridor_ct.csv` | disconnection by venous attenuation, and what the CT shows in the gap | `analyse.py` |
| `anatomy.csv`, `downstream.csv` | position of the junction, and the diameter measured across it | `analyse.py` |
| `repair.csv`, `known_truth.csv`, `decimation.csv` | closing and dilation, cuts of known length, and planes kept at wider intervals | `analyse.py` |
| `connectivity.csv`, `crosstab.csv` | the three classes on both grids | `supporting.py` |
| `controls.csv` | the same diameter measurement in the left iliac artery and the right iliac vein | `supporting.py` |
| `other_confluences.csv` | the same diameter measurement at five junctions of the chest and neck, in the cohorts, in the released CTs and with version 3.0.1, and paired with the left iliac vein | `confluence_tables.py` |
| `cohort.csv`, `characteristics.csv` | the cohorts, and disconnection by sex, age, and interval | `supporting.py` |
| `phase.csv`, `phase_agreement.csv` | contrast phase, estimated and recorded | `supporting.py` |
| `amos_reference.csv`, `coverage.csv`, `absent.csv` | the public AMOS vena cava labels, scan coverage, and absent labels | `supporting.py` |
| `scores.csv` | the class scores of the network inside the gap, and which gaps close at a lower score | `network_analyses.py` |
| `class_score.csv` | class scores interpolated instead of labels copied | `supporting.py` |
| `acquisition_summary.csv`, `acquisition_details.csv` | scanners and acquisition, as totals | `acquisition_table.py`, `supporting.py` |
| `further.csv`, `models.csv`, `evidence.csv`, `examples.csv` | narrowing by interval, the check of a mask, regression models, evidence on the gap, typical examinations | `further_analyses.py` |
| `failure_groups.csv` | the examinations by kind of failure | `analyse.py` |
| `structures.csv`, `annotation_junctions.csv` | 21 junctions in annotations and predictions, and the vascular junctions in the annotations | `mechanism_analyses.py`, `network_analyses.py` |
| `gap_origin.csv`, `inheritance.csv`, `overlap_own.csv` | annotation and prediction of the same CT: gaps, their place, and overlap | `mechanism_analyses.py` |
| `label_ends.csv`, `contact_area.csv` | width and contact area where two labels meet, in annotation and prediction | `mechanism_analyses.py` |
| `labels_narrow.csv`, `variant_narrowing.csv` | the diameter in the annotations, and with other settings, version 3.0.1 (`v3`) and VISTA3D, also paired with the main run | `mechanism_analyses.py` |
| `lumen.csv`, `profile.csv`, `lumen_simulation.csv`, `lumen_simulation_added.csv` | the width of the vessel on the CT against the mask, and a test in simulated vessels, with further stenoses, thicker slices, a neighboring artery, and a displaced centerline in the last file | `mechanism_analyses.py`, `lumen_simulation.py` |
| `review.csv` | further checks, named in the column `topic`: whether the mask shows which veins are narrowed on the CT, the position expected by chance, topology scores, the arterial crossing, VISTA3D without AMOS, the gaps of both versions of TotalSegmentator against the annotations (`released_v3`), the class scores where the annotation has vein at the boundary and the prediction has none (`pinch`), and collections or groups as units | `review_analyses.py` |
| `label_frequency.csv` | the region around the boundary that at least half of the annotations label, for veins and arteries | `label_frequency.py` |
| `experiment.csv`, `experiment_repeat.csv`, `experiment_design.csv` | networks trained on joined labels (`intact`) and on labels cut at the veins (`vein`), at the arteries and the esophagus (`others`), or at either in one half of the training cases each (`half`): junctions that are not joined, gaps, and Dice scores, for a first and a second training, and the size of the experiment | `mechanism_analyses.py` |
| `experiment_diameters.csv`, `experiment_diameters_repeat.csv` | the diameter measurement on the labels that these networks predicted. The first file also has TotalSegmentator (`total`) in the same examinations | `mechanism_analyses.py` |
| `reference_measurement.csv`, `flare.csv` | the diameter with the vena cava labels of AMOS and FLARE22 | `network_analyses.py`, `mechanism_analyses.py` |
| `variants.csv`, `variant_overlap.csv`, `repeat_voxels.csv`, `released_pairs.csv`, `unprocessed.csv` | the repeated run, TotalSegmentator 3.0.1 (`v3`), the network of version 2.17.0 with the CT interpolation of version 3.0.1 (`cubic`), resampled CTs, the fast mode, VISTA3D, the released CTs, examinations without an export | `variants.py` |
| `overlap.csv`, `overlap_candidates.csv` | the search for examinations shared with the released dataset. The second file has no rows because none was found | `overlap_compare.py` |
| `tool_agreement.csv` | `label_continuity.py` against these measurements | `validate_tool.py` |

## Recompute the tables

From the root of the repository, with the environment of `environment.yml`. The first command unpacks the records beside the
compressed files. `meta.csv` is part of the TotalSegmentator dataset (doi:10.5281/zenodo.10047292).

```bash
gunzip -kr Results/phase1_characterize/label_boundaries/records
```

```bash
D=Results/phase1_characterize/label_boundaries; R=$D/records; C=Code/phase1_characterize/label_boundaries; mkdir -p out
python $C/analyse.py --examinations $D/cases/examinations.csv.gz --known-truth $D/cases/known_truth.csv.gz \
    --sampling $D/cases/sampling.csv --ct15 $D/cases/ct15.csv --out out
python $C/network_analyses.py --examinations $D/cases/examinations.csv.gz --scores $R/class_scores --reference $R/reference_measurement.jsonl --annotations $R/annotation_junctions.jsonl --out out
python $C/mechanism_analyses.py --examinations $D/cases/examinations.csv.gz --structures $R/structures \
    --annotation-classes $R/annotation_classes.jsonl --released $R/released.jsonl --meta meta.csv \
    --released-narrowing $R/released_narrowing.jsonl --gap-origin $R/gap_origin.jsonl \
    --boundary-profile $R/boundary_profile.jsonl --contact-area $R/contact_area.jsonl --lumen $R/ct_lumen.jsonl \
    --flare $R/flare.jsonl --out out --epochs 250 --cases $D/cases/experiment_cases.json --cuts $R/experiment/cuts.jsonl \
    --experiment $R/experiment/first_training.jsonl --experiment-repeat $R/experiment/second_training.jsonl \
    --experiment-diameters $R/experiment/diameters_first_training.jsonl --experiment-diameters-repeat $R/experiment/diameters_second_training.jsonl \
    --variant-narrowing $R/variant_diameters_control.jsonl,$R/variant_diameters_ct15.jsonl,$R/variant_diameters_vista3d.jsonl,$R/variant_diameters_v3.jsonl,$R/variant_diameters_cubic.jsonl
python $C/confluence_tables.py --examinations $D/cases/examinations.csv.gz --cohorts $R/other_confluences --released $R/other_confluences/released.jsonl --labels $R/other_confluences/version3.jsonl --out out
python $C/review_analyses.py --examinations $D/cases/examinations.csv.gz --lumen $R/ct_lumen.jsonl --structures $D/tables/structures.csv --vista $R/vista3d.jsonl --topology $R/topology.jsonl --crossing $R/crossing.jsonl --pinch $R/boundary_scores.jsonl --released $R/released.jsonl --split meta.csv --released-v3 $R/released_version3.jsonl --out out/review.csv
```

`cases/experiment_cases.json` lists the training and the held-out CTs of the experiment, and `records/experiment/cuts.jsonl` the junctions
of each CT before and after the cuts. The trained networks and their predicted label maps are not included.

The last command gives all topics of `review.csv` except `chance`, which needs the centerlines of step 1, and `collections`, which needs the
table of `acquisition_table.py`. The records behind `label_frequency.csv` are parts of label maps and are not included.
`supporting.py` and `further_analyses.py` use the same files and the table of `acquisition_table.py`. The other tables need the
label maps or a GPU.
