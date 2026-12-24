# Result tables of the label-boundary analyses

These tables are written by the scripts in `Code/phase1_characterize/label_boundaries/`.

| Folder | Contents |
|---|---|
| `tables/` | The summary tables: every row is one quantity, with counts, percentages or medians, 95% confidence intervals (`lo`, `hi`), and P values where a test was made |
| `cases/` | Tables with one row per examination, or one row per examination and condition, and the examples shown in the figures (`figure_examples.csv`) |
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
| `outcomes.csv` | the change of every main result from the native to the inference grid in the same examinations, and the narrowing by subgroup | `outcomes.py` |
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
| `review.csv` | further checks, named in the column `topic`: whether the mask shows which veins are narrowed on the CT, the position expected by chance, topology scores, the arterial crossing, the largest ball that passes from one label to the other (`passage`), VISTA3D without AMOS, the gaps of both versions of TotalSegmentator against the annotations (`released_v3`), the class scores where the annotation has vein at the boundary and the prediction has none (`pinch`), and collections or groups as units | `review_analyses.py` |
| `label_frequency.csv` | the region around the boundary that at least half of the annotations label, for veins and arteries | `label_frequency.py` |
| `experiment.csv`, `experiment_repeat.csv`, `experiment_design.csv` | networks trained on joined labels (`intact`) and on labels cut at the veins (`vein`), at the arteries and the esophagus (`others`), or at either in one half of the training cases each (`half`): junctions that are not joined, gaps, and Dice scores, for a first and a second training, and the size of the experiment | `mechanism_analyses.py` |
| `experiment_diameters.csv`, `experiment_diameters_repeat.csv` | the diameter measurement on the labels that these networks predicted. The first file also has TotalSegmentator (`total`) in the same examinations | `mechanism_analyses.py` |
| `paired_width.csv`, `paired_profile.csv` | mask against CT in the same vessels: the percentage narrowed by more than each value, limits of agreement at five places, and the difference along the vessel with a band for all positions together | `paired_analyses.py` |
| `paired_origin.csv` | annotation against prediction of the same CT: odds ratios, standardized risks, and the size and height of the gap | `paired_analyses.py` |
| `paired_junctions.csv` | the rank correlation over the 21 junctions with participants or parts of the body resampled, and with other limits on label size and scan end | `paired_analyses.py` |
| `paired_training.csv`, `paired_cuts.csv` | the outcome of every examination for each network of the experiment, for each training, and what the cuts removed from the training labels | `paired_analyses.py` |
| `paired_cohort.csv` | equal weight for each participant or cohort, limits for examinations without a label, the relation with attenuation, and the classes under version 3.0.1 and VISTA3D | `paired_analyses.py` |
| `paired_masks.csv`, `paired_offsets.csv` | the contact between voxels that a connection needs, the contact area, and masks sampled from 16 starts against the share expected from the length of the gap | `paired_analyses.py` |
| `training_shares.csv` | networks of the experiment: the share of the training labels with a gap and the share of the predictions with a gap, at five junctions, in the held-out CTs and in the cohorts | `experiment_further.py` |
| `same_vessels.csv` | the vessels that were measured on the CT and segmented by the networks: narrowing on the CT, on the mask of TotalSegmentator (`total`), and on the mask of each network. One row per vessel is in `cases/same_vessels_points.csv` | `experiment_further.py` |
| `gap_contrast.csv`, `gap_and_veins.csv` | gaps by the difference in attenuation between vein and muscle, and the attenuation in the gap beside that of the two veins | `experiment_further.py` |
| `loss_optimum.csv` | the score that minimizes the training loss when only a share of the labels assigns a voxel to a vessel, for the settings of both networks | `loss_optimum.py` |
| `outline_check.csv` | the narrowing on the CT in seven examinations with two outlines of the lumen, without and with the exclusions beside the spine | `outline_check.py` |
| `phantom_measures.csv`, `phantom_measures_scenes.csv` | error of the measures on synthetic tubes of known width, narrowing, and gap, as a summary and by tube | `phantom_measures.py` |
| `attenuation_line.csv` | CT attenuation along the line between the nearest voxels of the two labels, in the two examples of a figure | `make_figures.py` |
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
python $C/review_analyses.py --examinations $D/cases/examinations.csv.gz --lumen $R/ct_lumen.jsonl --structures $D/tables/structures.csv --vista $R/vista3d.jsonl --topology $R/topology.jsonl --crossing $R/crossing.jsonl --pinch $R/boundary_scores.jsonl --released $R/released.jsonl --split meta.csv --released-v3 $R/released_version3.jsonl --arterial $R/arterial.jsonl --out out/review.csv
python $C/outcomes.py --examinations $D/cases/examinations.csv.gz --arterial $R/arterial.jsonl --right-vein $R/right_vein.jsonl --out out
python $C/paired_analyses.py --topic width --examinations $D/cases/examinations.csv.gz --lumen $R/ct_lumen.jsonl --out out
python $C/paired_analyses.py --topic profile --examinations $D/cases/examinations.csv.gz --lumen $R/ct_lumen.jsonl --out out
python $C/paired_analyses.py --topic training --examinations $D/cases/examinations.csv.gz --trainings $R/experiment/diameters_first_training.jsonl $R/experiment/diameters_second_training.jsonl --out out
python $C/paired_analyses.py --topic origin --examinations $D/cases/examinations.csv.gz --gap-origin $R/gap_origin.jsonl --boundary $R/boundary_profile.jsonl --meta meta.csv --out out
python $C/paired_analyses.py --topic junctions --examinations $D/cases/examinations.csv.gz --structures $R/structures --annotation-classes $R/annotation_classes.jsonl --out out
python $C/paired_analyses.py --topic cohort --examinations $D/cases/examinations.csv.gz --v3 $R/version3.jsonl --vista $R/vista3d.jsonl --out out
python $C/paired_analyses.py --topic masks --examinations $D/cases/examinations.csv.gz --grids $R/mask_grids.jsonl --out out
python $C/paired_analyses.py --topic offsets --examinations $D/cases/examinations.csv.gz --offsets $R/mask_offsets.jsonl --out out
python $C/paired_analyses.py --topic cuts --examinations $D/cases/examinations.csv.gz --cuts $R/experiment/cut_sizes.jsonl --out out
python $C/experiment_further.py tables --examinations $D/cases/examinations.csv.gz --lumen $R/ct_lumen.jsonl --cuts $R/experiment/cuts.jsonl --results $D/tables/experiment.csv $D/tables/experiment_repeat.csv --diameters $R/experiment/diameters_first_training.jsonl $R/experiment/diameters_second_training.jsonl --fronts $R/experiment/widths_first_training.jsonl $R/experiment/widths_second_training.jsonl --out out
python $C/loss_optimum.py --cuts $D/tables/paired_cuts.csv --out out/loss_optimum.csv
python $C/outline_check.py --first $R/ct_lumen_seven.jsonl --second $R/ct_lumen_seven_beside_the_spine.jsonl --out out/outline_check.csv
python $C/phantom_measures.py --out out/phantom_measures.csv
python $C/source_data.py --places $C/places.json --out out/Source_Data.xlsx
```

The last command writes the source data of the figures, one sheet per panel. It first compares every number that the figures draw from
single examinations with the summary tables, and stops if one differs.

`cases/experiment_cases.json` lists the training and the held-out CTs of the experiment, and `records/experiment/cuts.jsonl` the junctions
of each CT before and after the cuts. `records/experiment/cut_sizes.jsonl` holds the volume that each cut removed. `records/experiment/widths_*_training.jsonl` hold the
narrowing from front to back on the predicted labels, in the examinations in which the vessel was measured on the CT. The trained networks and their predicted label maps are not included.

`review_analyses.py` gives, with these inputs, all topics of `review.csv` except `chance`, which needs the centerlines of step 1, and `collections`, which needs the
table of `acquisition_table.py`. The records behind `label_frequency.csv` are parts of label maps and are not included.
`supporting.py` and `further_analyses.py` use the same files and the table of `acquisition_table.py`. The other tables need the
label maps or a GPU.
