# Known Issues

This repository is a published companion archive. Its code, notebooks, and exported assets are left unchanged. Anyone reusing the exported figures, summary JSON files, or notebook code should account for the three issues below.

## 1. Concept-shift figure and summary mislabel a 12.6 percentage-point accuracy rise as a drop

In `src/drift_lab/streams.py` (lines 88 to 93), the `concept_abrupt` stream shifts the logistic intercept from `-1.1` to `-0.35` alongside mild feature-weight changes, which raises the reference classifier's accuracy from `0.7826` before day 70 to `0.9081` from day 70 onward, an increase of `12.55` percentage points. Despite that increase, `src/drift_lab/export_figures.py` (line 107) titles `artifacts/story_assets/living_model_concept_regime_accuracy.png` `"Accuracy drop after label semantics change"`, and line 177 writes `"accuracy_drop_after_concept_shift": -0.12552857142857143` into `artifacts/story_assets/living_model_hub_summary.json`, where a negative drop indicates a gain.

Do not reuse the Story 3 figure title, the `-0.1255` summary field as an accuracy drop, or any claim that this simulation demonstrates an accuracy loss after concept shift. The actual accuracy change is `+0.1255` (`+12.6` percentage points, from `0.7826` to `0.9081`), verified in `artifacts/story_assets/living_model_concept_regime_accuracy.json` and by re-running `generate_stream("concept_abrupt")`.

A follow-up project should either change the post-shift weights (for example by flipping the sign of a primary feature) so concept shift genuinely lowers accuracy, or label the figure and metric as an accuracy shift paired with calibration error.

## 2. Full-series z-normalization leaks post-drift statistics into CUSUM detection

In `src/drift_lab/export_figures.py` (lines 118 to 131) and `scripts/write_practitioner_notebooks.py` (lines 318 to 347, which generate `notebooks/04_shift_vs_drift_noise.ipynb`), each 120-day daily signal is standardized by its full-series mean and standard deviation (including post-drift days 40 to 119) before calling `cusum_detect(..., threshold=4.0)`.

Do not reuse `cusum_alarm_day_gradual = 70` from `artifacts/story_assets/living_model_shift_noise_compare.json` or the claim that CUSUM at threshold `4.0` remains alarm-free on seasonal noise.

Under full-series normalization, `gradual` alarms at day `70` and `noise` returns `None`. When standardized causally with a 24-day or 30-day pre-drift reference window, `gradual` false-alarms at day `25` (15 days before drift starts on day `40`) and `noise` false-alarms at day `58`. Under a 40-day reference window, `gradual` alarms at day `22` and `noise` alarms at day `90`. Causal alarm days depend on both reference window length and detector threshold.

A follow-up project should fit normalization parameters strictly on a pre-drift reference window and calibrate CUSUM slack and threshold to control false alarms during the stable period.

## 3. Training rows are duplicated bit-for-bit in the monitoring baseline

`build_ledger_route_model` (`src/drift_lab/streams.py`, lines 68 to 112 and 139 to 144) fits the reference logistic model on days `0` to `29` of `generate_stream("stable", cfg)` with `seed = 42`. `export_all` (`src/drift_lab/export_figures.py`, lines 44 to 80) then generates `covariate_gradual` with the same `seed = 42` and identical generating parameters for days `0` to `39`, making all `6,000` monitoring rows in days `0` to `29` (out of `24,000` total) bit-for-bit identical to the training rows.

Do not treat the Story 1 days `0` to `29` monitoring accuracy (`0.7777`) or baseline PSI (`0.0000` on days `0` to `29`) as out-of-sample measurements. Generating `covariate_gradual` with an independent seed (`seed = 43`) gives days `0` to `29` accuracy `0.7847` and feature PSI `0.0018`.

A follow-up project should assign distinct random seeds to training and monitoring streams.
