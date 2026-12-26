# Requirement to code to test

Every SRS requirement, where it is built and what checks it. The last column says what
is still open. "Automated" means a test in `tests/` fails if the requirement is broken.

States used below:

- **Done**: built and checked by an automated test.
- **Needs data**: built and tested on generated pictures; the real figure exists only
  after the workflow has run on the dataset.
- **Needs people**: built; the acceptance check in the SRS is a manual or team activity.
- **Not built**: outside what code can settle, or waiting for a decision.

## Interfaces

| ID | Requirement | Built in | Checked by | State |
| --- | --- | --- | --- | --- |
| IF-01 | Capture and upload controls for desktop and mobile | `web/index.html`, `web/app.js` | `test_web_static.py::test_if01_…`, `test_browser.py::test_camera_capture_…`, `test_upload_flow_…` | Done in headless Chrome. Real phones: needs people |
| IF-02 | JPEG or PNG, at most 10 MB, at least 64 x 64 | `imaging.py::inspect_image` | `test_imaging.py` (boundaries inclusive), `test_api.py::test_413_…`, `test_415_…`, `test_422_…` | Done. The SDD's extra pixel limit: DECISIONS D-04 |
| IF-03 | `POST /api/v1/assess` returns scores and decision | `service/app.py` | `test_api.py::test_if03_…`, `test_openapi_document_…` | Done |
| IF-04 | Failures reported without a decision | `errors.py`, `service/app.py` | `test_api.py` (`assert_error` on every failure), `test_supervisor.py` | Done |
| IF-05 | Keyboard, NVDA, TalkBack, VoiceOver | `web/` | Keyboard: `test_browser.py::test_whole_workflow_with_the_keyboard_only`. Screen readers: `docs/ACCESSIBILITY_TESTING.md` | Keyboard done. Screen readers: needs people |
| IF-06 | Speak Result | `web/app.js::speak` | `test_browser.py::test_if06_if07_…` | Done. Audible output: needs people |
| IF-07 | Automatic speech, off by default | `web/app.js` | `test_web_static.py::test_if07_…`, `test_browser.py::test_if06_if07_…` | Done |
| IF-08 | Phone demo over trusted HTTPS | `deploy/`, `rr serve --ssl-certfile` | `test_scripts_and_deploy.py` checks the files agree with each other | Needs people: deploy and open it on a phone |

## Functions

| ID | Requirement | Built in | Checked by | State |
| --- | --- | --- | --- | --- |
| FR-01 | Three separate scores | `model.py`, `pipeline.py` | `test_features_model_bundle.py::test_fr01_…` | Done |
| FR-02 | Frozen thresholds give Continue, Unsure or Retake | `decision.py` | `test_decision.py::test_fr02_boundary_…`, `test_api.py::test_response_agrees_with_the_frozen_thresholds_…` | Done |
| FR-03 | Blur and darkness advice only after Retake | `decision.py`; `web/app.js` for the repeated-blur text | `test_decision.py::test_fr03_…`, `test_browser.py::test_ext06_…` | Done |
| FR-04 | Decision and message as text, plus Speak Result | `web/` | `test_browser.py::test_camera_capture_announces_…` | Done |
| FR-05 | New photo, and Use This Photo, after every result | `web/app.js` | `test_browser.py::test_fr05_…` | Done |
| FR-06 | Error without a decision when validation or inference fails | `service/`, `web/app.js::fail` | `test_api.py::test_worker_errors_and_crashes_…`, `test_browser.py::test_fr06_…` | Done |

## Thresholds

| ID | Requirement | Built in | Checked by | State |
| --- | --- | --- | --- | --- |
| THR-01 | TU: highest recall with unnecessary retakes at most 10% | `research/thresholds.py::select_upper` | `test_thresholds.py::test_thr01_…` (compared with a brute-force search) | Needs data |
| THR-02 | TL: highest candidate below TU within the 10% limit | `select_lower` | `test_thresholds.py::test_thr02_…` | Needs data |
| THR-03 | TB and TD by tuning F1; everything frozen before the holdout | `select_f1`, `research/freeze.py` | `test_thresholds.py::test_thr03_…`, `test_research_pipeline.py::test_thr03_nothing_can_be_retuned_…`, `test_holdout_is_blocked_when_…` | Needs data |
| THR-04 | A holdout rate above 10% is reported as unmet, never retuned | `research/evaluate.py` | `test_research_pipeline.py::test_thr04_…` | Needs data |

## Data

| ID | Requirement | Built in | Checked by | State |
| --- | --- | --- | --- | --- |
| DR-01 | Official JSON identifiers and vote counts | `research/annotations.py` | `test_manifest.py::test_dr01_…`, `test_official_annotations.py::test_dr01_split_sizes` (real label files) | Done for labels. Photos: needs data |
| DR-02 | 15% of 23,431 for tuning, 85% for fitting | `research/manifest.py::assign_splits` | `test_manifest.py::test_documented_split_sizes_…`, `test_official_annotations.py::test_dr02_…` (19,916 and 3,515 on the real labels) | Done for labels. Final sizes depend on duplicates found in the photos |
| DR-03 | The 7,750 validation photos are an untouched holdout | `manifest.py`, `freeze.py::require_freeze` | `test_manifest.py::test_dr02_dr03_…`, `test_research_pipeline.py` (`frozen` fixture) | Done |
| DR-04 | Duplicates and JPEG versions stay in one split | `research/duplicates.py` | `test_manifest.py::test_dr04_…`, `test_planted_duplicates_…` | Needs data: review `duplicate_pairs.csv` (D-08) |
| DR-05 | Vote rules 2, 2 and 3 of 5 | `annotations.py::apply_label_rules` | `test_manifest.py::test_dr05_…`, `test_official_annotations.py::test_dr05_…` (3,279, 476, 751, 192, 96, 284) | Done |
| DR-06 | Manifest with ID, dimensions, votes and split | `manifest.py::build_manifest` | `test_manifest.py::test_dr06_…` | Needs data |
| DR-07 | Exploratory data analysis | `research/eda/` (`rr eda`; `docs/EDA.md`) | `test_eda.py`: label tables by hand, a full run on generated pictures, and the official label files when present | Label analysis done on the official label files; the photo analysis needs the photos |

## Models

| ID | Requirement | Built in | Checked by | State |
| --- | --- | --- | --- | --- |
| MR-01 | Five handcrafted measures | `features/handcrafted.py` | `test_features_model_bundle.py::test_mr01_…`, `test_sdd_laplacian_and_sobel_settings_are_pinned` | Done |
| MR-02 | Pooled features from a frozen pretrained ResNet-18 | `features/deep.py` | `test_deep.py::test_mr02_…` with an untrained, seeded backbone | Code done. Pretrained weights: needs data |
| MR-03 | Three class-weighted logistic regressions per feature set | `research/train.py` | `test_research_pipeline.py::test_mr03_…`, `test_scaler_statistics_…` | Needs data |
| MR-04 | Compare 320 and 480, lock one; full frame, no crop | `research/selection.py`, `imaging.py` | `test_research_pipeline.py::test_selection_…`, `test_imaging.py::test_resize_never_crops_or_pads_…` | Needs data, on the reference CPU (D-11) |
| MR-05 | Seeded random baseline; versions and seeds recorded | `research/evaluate.py::random_baseline`, `research/envinfo.py` | `test_research_pipeline.py::test_mr05_…` | Needs data |
| MR-06 | AP and F1 per task; retake recall, unnecessary-retake rate, Unsure share | `research/metrics.py`, `evaluate.py` | `test_metrics_stats.py`, `test_research_pipeline.py::test_mr06_every_metric_comes_with_its_counts` | Needs data |

## Quality

| ID | Requirement | Built in | Checked by | State |
| --- | --- | --- | --- | --- |
| NFR-01 | Keyboard access and announcements of controls, status and results | `web/` | `test_browser.py` (live regions, focus, keyboard); manual scripts | Needs people for the screen-reader passes |
| NFR-02 | Assess applicable WCAG 2.2 AA criteria | `web/` | `test_browser.py::test_automated_accessibility_rules`, `test_colour_schemes_keep_text_contrast`, `test_reflow_…`; checklist in `docs/ACCESSIBILITY_TESTING.md` | Automated part done. Checklist: needs people |
| NFR-03 | CPU only; machine and versions recorded | `research/envinfo.py`, `research/benchmark.py` | Written into selection, freeze and report files | Needs data, on the reference machine |
| NFR-04 | At most 2 s at the 95th percentile over 100 photos | `rr benchmark` | Reported as met or unmet with the machine it ran on | Needs data |
| NFR-05 | Temporary images gone within 60 s; no image bytes in logs | `service/spool.py`, `service/logs.py` | `test_api.py::test_nfr05_…`, `test_large_uploads_spool_…`, `test_orphaned_temp_files_…`, `test_logging_refuses_binary_data` | Done |
| NFR-06 | Browser clears the photo on close, End Session, replacement or 15 minutes; no persistent storage | `web/app.js` | `test_browser.py::test_end_session_…`, `test_inactivity_warning_…`, `test_nfr06_…`, `test_web_static.py::test_nfr06_…` | Done |
| SEC-01 | New participant data only with approval and consent | none | none | Not built: the project collects nothing new. Applies if EXT-05 goes ahead |
| SEC-02 | HTTPS; research data restricted to approved members | `deploy/Caddyfile`; audits write photos locally only | none for access control | Needs people |
| SEC-03 | Retention schedule before sensor collection | none | none | Not built: a team document |

## Extensions

| ID | Requirement | Built in | State |
| --- | --- | --- | --- |
| EXT-01 | MobileNetV3-Small or EfficientNet-B0 comparison | Add a candidate with `extension: true` in the config; it gets thresholds, a bundle and a holdout row. `test_deep.py::test_ext01_…` | Needs data |
| EXT-02 | Model at most 50 MB, memory at most 512 MB | `rr benchmark` | Needs data |
| EXT-03 | Framework comparison | none | Not built: waits for faculty |
| EXT-04 | 320 and 480 features combined | A candidate with `long_edges: [320, 480]`. `test_deep.py::test_ext04_…`, `test_features_model_bundle.py::test_two_sizes_…` | Needs data |
| EXT-05 | Sensor fusion | none | Not built: needs consented data |
| EXT-06 | Repeated blur reported, never hardware damage | `web/app.js`, `constants.py::MSG_REPEATED_BLUR`; switch `RR_FEATURE_REPEATED_BLUR` | Done; text and counting rule to be confirmed (D-06, D-07) |

## Evaluation plan

| Section | Built in | Checked by |
| --- | --- | --- |
| 5, threshold rules | `research/thresholds.py` | `test_thresholds.py` |
| 6, decision metrics and denominators | `research/metrics.py` | `test_metrics_stats.py::test_decision_metrics_use_the_plan_definitions_…` |
| 7.1 and 7.2, JPEG experiment and transitions | `research/jpeg_experiment.py` | `test_experiments_units.py`, `test_research_pipeline.py::test_jpeg_experiment_…` |
| 7.3, native-resolution patches and ablation | `research/native_patch.py` | `test_experiments_units.py`, `test_research_pipeline.py::test_native_experiment_…` |
| 7.4, 8.1, 8.2, human audits | `research/audits.py` | `test_research_pipeline.py::test_audit_samples_are_blinded_fixed_and_analysable` |
| 9, subgroups | `research/evaluate.py::subgroup_recall` | `test_research_pipeline.py::test_subgroups_lighting_comparison_and_sensitivity_are_present` |
| 10, Wilson, bootstrap, McNemar, Fisher | `research/stats.py` | `test_metrics_stats.py` (against published values and SciPy) |

## SRS 1.6 additions

| ID | Requirement | Built in | Checked by | State |
| --- | --- | --- | --- | --- |
| FR-01 (1.6) | Seven scores | `pipeline.py`, `model.py` | `test_api.py::test_if03_…`, `test_features_model_bundle.py` | Done |
| FR-03 (1.6) | Advice for six flaws, Retake-only, at most two messages | `decision.py` | `test_decision.py::test_each_new_flaw_…`, `test_at_most_two_messages_…` | Done |
| FR-07 | `issues` with every decision | `decision.py`, `service/app.py` | `test_decision.py::test_issues_are_reported_…`, `test_api.py` | Done |
| THR-03 (1.6) | F1 cutoffs for all six flaws | `research/thresholds.py` | `test_thresholds.py`, `test_research_pipeline.py` | Done; real values need data |
| DR-08 | Two unseen test sets, training photos removed | `research/external*.py` | `test_external_api.py`, `test_research_pipeline.py::test_dr08_…` | Needs data |
| DR-09 | Synthetic flaws only in CV training folds and the stress test | `research/augment.py`, `cv.py`, `stress.py` | `test_methods.py`, `test_research_pipeline.py::test_cross_validation_…`, `test_stress_…` | Needs data |
| MR-06 (1.6) | ROC-AUC beside AP; SSIM in the JPEG experiment | `research/evaluate.py`, `jpeg_experiment.py`, `metrics.py` | `test_methods.py::test_roc_auc_…`, `test_ssim_…` | Needs data |
| MR-07 | PSI, JSD and proxy metrics on unseen sets | `research/external.py`, `drift.py` | `test_external_api.py::test_psi_…`, `test_research_pipeline.py::test_mr07_…` | Needs data |
| MR-08 | Grad-CAM, saliency, IoU with answer regions | `research/explain.py` | `test_deep.py::test_mr08_…`, `test_research_pipeline.py::test_stress_test_and_explanations_…` | Needs data |
| MR-09 | Stratified group k-fold CV, model sweep, hybrid, ensemble, corrected t-test | `research/cv.py` | `test_methods.py`, `test_research_pipeline.py::test_cross_validation_…` | Needs data |
| EXT-07 | Caption weak label | `research/captions.py`, `cv.py` | `test_research_pipeline.py::test_cross_validation_…` | Needs data |
| EXT-08 | API baselines | `research/api_baseline.py` | `test_external_api.py` (mocked), `test_research_pipeline.py::test_ext08_…` | Local done; cloud needs keys |
| EXT-09 (1.7) | Rain, dust, water, old, blurry and degraded detected with confidence scores | `conditions.py`, `research/condition_synth.py`, `research/conditions_fit.py`, `pipeline.py`, `service/`, `web/`, `rr conditions` | `test_conditions.py` (cues, model file, dose-response per condition, detection, never changes the decision, API, switch, broken model, CLI fit and evaluate), `test_api.py::test_if03_…`, `test_browser.py::test_camera_capture_…` (shown and spoken) | Done on synthetic conditions; accuracy on real photos needs labelled photos (`docs/CONDITIONS.md`) |
| SEC-04 | No user photo to an outside service | `research/api_baseline.py` (dataset photos only, opt-in) | `test_external_api.py::test_cloud_providers_need_…` | Done |
