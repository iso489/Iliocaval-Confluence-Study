# Boundaries between labels: where two labels of one vessel meet

These scripts ask whether labels that divide one structure meet, how wide the mask is where they do, where a gap comes from,
and what a diameter measured across the boundary returns. They use the functions of `Code/phase1_characterize/` and
`Code/common/`.

## Order

| Step | Script | Needs | Writes |
|---|---|---|---|
| 1 | `examination_measures.py` | CTs, label maps on both grids | gaps, diameters, attenuation, and the cut masks, as one JSON line per examination |
| 2 | `arterial_control.py` | the same | the same diameter measurement in the left iliac artery and the right iliac vein |
| 2 | `other_confluences.py` | the same, and the released dataset with the label maps of step 4 | the same diameter measurement at five junctions of the chest and neck |
| 3 | `reference_checks.py`, `reference_measurement.py` | CTs, the public AMOS and SAROS labels | scan coverage, the AMOS vena cava label against the predicted one, and the diameter with either label |
| 4 | `gpu_variants.py`, `gap_scores.py`, `vista3d_run.py` | CTs, model weights, a GPU | the repeated run, TotalSegmentator 3.0.1, its CT interpolation with the network of version 2.17.0, resampled CTs, the fast mode, the released CTs, examinations without an export, the class scores of the network inside the gap, VISTA3D |
| 5 | `repeat_difference.py` | label maps of the repeated and the standard run | voxels that only one of the two runs labels |
| 6 | `annotation_junctions.py`, `structure_junctions.py` | the released TotalSegmentator dataset, label maps | 21 junctions between labels, in the annotations and in the predictions |
| 7 | `gap_origin.py`, `boundary_profile.py`, `contact_area.py` | the released dataset, the label maps predicted for its CTs (step 4) | gap, width at the boundary, and contact area, in the annotation and the prediction of the same CT |
| 7 | `topology_metrics.py`, `pinch_scores.py`, `label_frequency.py` | the same, and the stored scores of `gap_scores.py --released-zip` | overlap and topology scores of the merged vessel labels, the vein scores where the prediction leaves out annotated vein, and how often the annotations label each place around the boundary |
| 7 | `arterial_crossing.py` | label maps on the inference grid | the distance from the boundary of the vein labels to the right common iliac artery and to its crossing |
| 7 | `label_experiment.py` | the released dataset, the records of step 6, CTs, nnU-Net, a GPU | four networks trained on the same CTs with joined or cut labels, the junctions in their predictions, and the diameter measured on them |
| 8 | `second_reference.py` | FLARE22 and a GPU, or the label maps of step 4 | the diameter with the FLARE22 vena cava label, in the released annotations, and with other settings |
| 9 | `ct_lumen.py`, `lumen_simulation.py` | CTs, label maps on the native grid (the simulation needs no input) | the width of the vessel on the CT, and a test of that width in simulated vessels |
| 10 | `overlap_fingerprints.py`, `overlap_compare.py` | label maps, the released dataset | a search for examinations shared by the cohorts and the released dataset |
| 11 | `acquisition_headers.py`, `phase_estimate.py`, `acquisition_table.py` | public DICOM headers, dataset metadata, step 1 | recorded acquisition and estimated contrast phase |
| 12 | `build_tables.py` | step 1 | one row per examination, one row per cut mask |
| 13 | `sampling_experiment.py` | label maps on the native grid | planes kept at wider intervals, with one row per examination, interval, and offset |
| 13 | `mask_measures.py` | label maps on both grids | the contact between voxels that a connection needs, the contact area, and the masks sampled from 16 starts |
| 13 | `phantom_measures.py` | nothing | the error of the measures on synthetic tubes of known width, narrowing, and gap |
| 13 | `mask_measures.py` | label maps on both grids | the contact between voxels that a connection needs, the contact area, and the masks sampled from 16 starts |
| 13 | `phantom_measures.py` | nothing | the error of the measures on synthetic tubes of known width, narrowing, and gap |
| 14 | `variants.py`, `analyse.py`, `supporting.py`, `further_analyses.py`, `network_analyses.py`, `mechanism_analyses.py`, `confluence_tables.py`, `review_analyses.py`, `outcomes.py`, `paired_analyses.py` | the records above | the summary tables |
| 15 | `source_data.py` | the published tables and measurements, named in `places.json` | the source data of the charts, one sheet per panel |
| 16 | `make_figures.py` | the same, with the CTs, label maps, and renderings of the examples | the seven figures |

`boundary_statistics.py` holds the statistics: resampling of participants within cohorts, the clustered McNemar test, and
Holm's adjustment. `figure_data.py` holds the numbers of every chart and compares them with the summary tables, `figure_style.py` the
look of the figures, `figure_pictures.py` the pictures of single examinations, and `figure_cases.py`, `figure_new.py`, and `figure_kept.py` the
layout of each figure. `figure_data.py` holds the numbers of every chart and compares them with the summary tables, `figure_style.py` the
look of the figures, `figure_pictures.py` the pictures of single examinations, and `figure_cases.py`, `figure_new.py`, and `figure_kept.py` the
layout of each figure. `coverage_sheet.py` draws the examinations excluded for coverage, and `validate_tool.py` compares the program in
`Code/label_continuity/` with these measurements. Every script describes its input and output at the top and with `--help`.

The resulting tables, and the commands that recompute them from the published measurements, are in
`Results/phase1_characterize/label_boundaries/`.

## Inputs

A manifest is a JSON list with one entry per examination (`cohort`, `case`, and the paths of its images). `--grid-root` is the
folder with the two label maps of each examination, `native_multilabel.nii.gz` and `internal_multilabel.nii.gz`. Images,
masks, and model weights are not distributed. Besides the packages in `environment.yml`, steps 4 and 8 need TotalSegmentator
2.17.0 with PyTorch, the variants `v3` and `released_v3` of `gpu_variants.py` need TotalSegmentator 3.0.1, `label_experiment.py` needs nnU-Net 2.8.1, and `vista3d_run.py` needs MONAI and safetensors.

The examinations shown in the figures are listed in `Results/phase1_characterize/label_boundaries/cases/figure_examples.csv`, by panel.

The examinations shown in the figures are listed in `Results/phase1_characterize/label_boundaries/cases/figure_examples.csv`, by panel.

## Tests

```bash
python -m pytest -q Code/phase1_characterize/label_boundaries Code/label_continuity
```

The tests use synthetic shapes and tables only.
