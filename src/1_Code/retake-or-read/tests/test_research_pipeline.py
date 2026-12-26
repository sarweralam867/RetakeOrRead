"""The whole offline workflow on synthetic data, including the rules that protect the holdout.

Covers SRS MR-03 to MR-06, THR-01 to THR-04 and DR-03 as a process: train, select, tune,
freeze, evaluate once, compression experiment, native experiment and the audits.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retake_or_read.bundle import load_bundle
from retake_or_read.constants import TARGETS
from retake_or_read.research import audits, synthetic
from retake_or_read.research.config import ConfigError, load_config
from retake_or_read.research.evaluate import run_holdout_evaluation
from retake_or_read.research.extract import base_specs, extract_for_candidates, extract_split, load_matrix
from retake_or_read.research.freeze import (
    FreezeError,
    access_log_path,
    record_path,
    require_freeze,
    run_freeze,
    run_thresholds,
    start_new_experiment,
)
from retake_or_read.research.jpeg_experiment import run_jpeg_experiment
from retake_or_read.research.manifest import FIT, HOLDOUT, TUNE, build_manifest, load_manifest, split_frame
from retake_or_read.research.native_patch import run_native_experiment
from retake_or_read.research.selection import apply_rule, run_selection
from retake_or_read.research.train import load_scorer, load_scores, scores_file, train_all

CANDIDATES = [
    {"name": "handcrafted_320", "extractor": "handcrafted", "long_edges": [320]},
    {"name": "handcrafted_480", "extractor": "handcrafted", "long_edges": [480]},
    {
        "name": "handcrafted_log_480",
        "extractor": "handcrafted",
        "long_edges": [480],
        "log1p_sharpness": True,
        "extension": True,
    },
]


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """Manifest, features, training, selection, thresholds and freeze, run once for this module."""
    root = tmp_path_factory.mktemp("experiment")
    synthetic.generate_dataset(root / "data", n_train=360, n_val=140, seed=4)
    overrides = synthetic.config_overrides(root / "data", root / "work", root / "bundles", CANDIDATES)
    overrides["selection"] = {"ap_tolerance": 0.005, "latency_images": 12, "latency_warmup": 2}
    overrides["project"] = {"synthetic_data": True}  # as config/synthetic.yaml declares for a dry run
    cfg = load_config(None, overrides)
    build_manifest(cfg, workers=2, progress=False)
    manifest = load_manifest(cfg)
    extract_for_candidates(cfg, manifest, cfg.candidates, (FIT, TUNE), workers=2, progress=False)
    records = train_all(cfg, manifest)
    selection = run_selection(cfg, manifest)
    return {"cfg": cfg, "manifest": manifest, "records": records, "selection": selection, "root": root}


@pytest.fixture(scope="module")
def frozen(experiment):
    cfg, manifest = experiment["cfg"], experiment["manifest"]
    # DR-03: the holdout cannot even be read for modelling before the freeze.
    with pytest.raises(FreezeError, match="no freeze record"):
        extract_split(cfg, manifest, HOLDOUT, base_specs([cfg.candidates[0].spec]), progress=False)
    with pytest.raises(FreezeError):
        run_holdout_evaluation(cfg, manifest, progress=False)
    thresholds = run_thresholds(cfg, manifest)
    record = run_freeze(cfg, manifest)
    return {**experiment, "thresholds": thresholds, "record": record}


# Training and selection
def test_mr03_one_converged_classifier_per_target_and_candidate(experiment):
    assert [r["candidate"] for r in experiment["records"]] == [c["name"] for c in CANDIDATES]
    for record in experiment["records"]:
        assert set(record["targets"]) == set(TARGETS)
        assert all(t["converged"] for t in record["targets"].values())
        assert record["scaler_fitted_on"] == FIT and record["classifier"]["class_weight"] == "balanced"


def test_scaler_statistics_come_from_the_fitting_partition_only(experiment):
    cfg, manifest = experiment["cfg"], experiment["manifest"]
    candidate = cfg.candidate("handcrafted_320")
    x_fit = load_matrix(cfg, candidate.spec, FIT, split_frame(manifest, FIT)["image_id"].tolist())
    scorer = load_scorer(cfg, "handcrafted_320")
    assert np.allclose(scorer.mean, x_fit.mean(axis=0)) and np.allclose(scorer.scale, x_fit.std(axis=0))


def test_tuning_scores_are_exactly_what_the_runtime_scorer_produces(experiment):
    cfg = experiment["cfg"]
    ids, scores = load_scores(scores_file(cfg, "handcrafted_480", TUNE))
    x_tune = load_matrix(cfg, cfg.candidate("handcrafted_480").spec, TUNE, ids)
    scorer = load_scorer(cfg, "handcrafted_480")
    assert np.array_equal(scores[3], scorer.scores(x_tune[3]))  # scored alone, as the service does


def test_models_beat_chance_on_tuning_data(experiment):
    selection = experiment["selection"]
    for entry in selection["candidates"].values():
        assert entry["tuning_ap"]["blur"] > 0.6 and entry["tuning_ap"]["unrecognizability"] > 0.4


def test_selection_follows_the_sdd_rule_and_records_the_machine(experiment):
    selection = experiment["selection"]
    core = {n: e for n, e in selection["candidates"].items() if not e["extension"]}
    best = max(core.values(), key=lambda e: e["ap"])
    contenders = [e for e in core.values() if best["ap"] - e["ap"] <= 0.005]
    expected = min(contenders, key=lambda e: e["p95_ms"])["name"] if len(contenders) > 1 else best["name"]
    assert selection["selected"] == expected
    assert (
        "handcrafted_log_480" in selection["extension_candidates"]
        and selection["selected"] != "handcrafted_log_480"
    )
    assert selection["environment"]["machine"]["cpu_model"] and selection["latency_measured"]


def test_selection_rule_cases():
    assert (
        apply_rule([{"name": "a", "ap": 0.80, "p95_ms": 50}, {"name": "b", "ap": 0.70, "p95_ms": 5}], 0.005)[
            "winner"
        ]
        == "a"
    )
    close = apply_rule(
        [{"name": "a", "ap": 0.800, "p95_ms": 50}, {"name": "b", "ap": 0.796, "p95_ms": 5}], 0.005
    )
    assert close["winner"] == "b" and "fastest" in close["reason"]
    unmeasured = apply_rule(
        [{"name": "a", "ap": 0.800, "p95_ms": None}, {"name": "b", "ap": 0.796, "p95_ms": None}], 0.005
    )
    assert unmeasured["winner"] == "a" and unmeasured["latency_missing"]


# Thresholds and freeze
def test_thr01_to_thr03_frozen_thresholds_equal_the_tuning_result(frozen):
    cfg = frozen["cfg"]
    for name, payload in frozen["thresholds"].items():
        bundle = load_bundle(cfg.bundles_dir / name)
        assert (
            bundle.thresholds.to_dict()
            == payload["thresholds"]
            == frozen["record"]["bundles"][name]["thresholds"]
        )
        summary = payload["summary"]
        assert summary["TU"]["unnecessary_retake_rate"]["value"] <= 0.10 + 1e-12
        assert summary["TL"]["unrecognizable_to_continue_rate"]["value"] <= 0.10 + 1e-12
        for table in ("TU", "TL", "TB", "TD", "TF", "TR", "TE", "TO"):
            assert (
                cfg.work_dir / "thresholds" / name / f"candidates_{table}.csv"
            ).is_file()  # the audit trail


def test_freeze_writes_verified_bundles_for_both_roles_and_a_deployed_copy(frozen):
    cfg, record = frozen["cfg"], frozen["record"]
    assert set(record["bundles"]) == {record["selected"], "handcrafted_log_480"}
    deployed = load_bundle(cfg.bundles_dir / "deployed", record["deployed_manifest_sha256"])
    assert deployed.config["role"] == "selected" and deployed.model_version == cfg.model_version
    assert (
        deployed.config["seed"] == cfg.seed and "libraries" in deployed.config
    )  # MR-05: versions and seeds recorded
    assert require_freeze(cfg)["selected"] == record["selected"]


def test_a_dry_run_on_generated_pictures_is_marked_in_bundles_and_reports(frozen, report):
    cfg, record = frozen["cfg"], frozen["record"]
    assert record["synthetic_data"] is True and report["synthetic_data"] is True
    for name in [*record["bundles"], "deployed"]:
        assert load_bundle(cfg.bundles_dir / name).synthetic is True  # the web page then shows its warning
    for path in (
        cfg.work_dir / "reports" / "holdout" / "summary.md",
        cfg.work_dir / "selection" / "selection.md",
    ):
        assert path.read_text(encoding="utf-8").startswith("> **Synthetic data.**"), path

    real = load_config(None, {})
    assert real.synthetic_data is False and real.with_data_notice("# Report") == "# Report"
    dry_run = load_config(Path(__file__).resolve().parents[1] / "config" / "synthetic.yaml")
    assert dry_run.synthetic_data is True and dry_run.modelling_sha256() != real.modelling_sha256()
    assert all(not candidate.spec.is_deep for candidate in dry_run.candidates)  # the dry run needs no PyTorch


def test_thr03_nothing_can_be_retuned_or_refrozen(frozen):
    cfg, manifest = frozen["cfg"], frozen["manifest"]
    with pytest.raises(FreezeError):
        run_thresholds(cfg, manifest)
    with pytest.raises(FreezeError):
        run_freeze(cfg, manifest)


def test_holdout_is_blocked_when_configuration_or_bundle_changes_after_the_freeze(frozen):
    cfg = frozen["cfg"]
    changed = load_config(
        None, {**cfg.raw, "thresholds": {**cfg.raw["thresholds"], "max_unnecessary_retake_rate": 0.2}}
    )
    with pytest.raises(FreezeError, match="configuration changed"):
        require_freeze(changed)
    target = cfg.bundles_dir / frozen["record"]["selected"] / "model_config.json"
    original = target.read_text()
    try:
        target.write_text(original.replace('"TU"', '"TU" '))
        with pytest.raises(FreezeError, match="no longer matches"):
            require_freeze(cfg)
    finally:
        target.write_text(original)
    require_freeze(cfg)


def test_config_validation():
    with pytest.raises(ConfigError):
        load_config(
            None, {"evaluation": {"bootstrap_resamples": 500, "confidence": 0.95}}
        )  # the plan requires at least 2,000
    with pytest.raises(ConfigError):
        load_config(
            None, {"candidates": [{"name": "a", "extractor": "handcrafted", "long_edges": [320]}] * 2}
        )
    with pytest.raises(ValueError):
        load_config(None, {"candidates": [{"name": "a", "extractor": "resnet99", "long_edges": [320]}]})


# Holdout evaluation
@pytest.fixture(scope="module")
def report(frozen):
    return run_holdout_evaluation(frozen["cfg"], frozen["manifest"], workers=2, progress=False)


def test_mr06_every_metric_comes_with_its_counts(report, frozen):
    selected = frozen["record"]["selected"]
    model = report["models"][selected]
    for target in TARGETS:
        entry = model["targets"][target]
        assert 0.0 <= entry["average_precision"] <= 1.0 and entry["n"] == 140
        for at in entry["at_cutoff"].values():
            assert at["tp"] + at["fp"] + at["fn"] + at["tn"] == 140
    assert set(model["targets"]["unrecognizability"]["at_cutoff"]) == {"TU", "TF_unrecognizability"}
    decisions = model["decisions"]
    for key in ("retake_recall", "unnecessary_retake_rate", "unsure_share", "retake_precision"):
        assert {"value", "numerator", "denominator", "ci_low", "ci_high"} <= set(decisions[key])
    assert decisions["retake_recall"]["denominator"] == report["holdout"]["positives"]["unrecognizability"]
    assert (
        decisions["unnecessary_retake_rate"]["denominator"]
        == 140 - report["holdout"]["positives"]["unrecognizability"]
    )


def test_thr04_target_status_is_reported_as_measured(report, frozen):
    for model in report["models"].values():
        target = model["decisions"]["unnecessary_retake_target"]
        measured = model["decisions"]["unnecessary_retake_rate"]["value"]
        assert target["status"] == ("met" if measured <= 0.10 else "unmet")
    cfg = frozen["cfg"]
    log = [json.loads(line) for line in access_log_path(cfg).read_text().splitlines()]
    assert log and log[-1]["command"] == "evaluate"  # every holdout read is recorded


def test_mr05_random_baseline_is_seeded_and_uses_fitting_prevalence(report, frozen):
    cfg, manifest = frozen["cfg"], frozen["manifest"]
    baseline = report["random_baseline"]
    fit = split_frame(manifest, FIT)
    assert baseline["targets"]["blur"]["prevalence_used"] == pytest.approx(fit["blur"].mean())
    assert baseline["decisions"]["unsure_share"]["numerator"] == 0  # no Unsure state
    again = run_holdout_evaluation(cfg, manifest, workers=2, progress=False)
    assert again["random_baseline"]["targets"] == baseline["targets"]
    assert again["models"] == report["models"]  # the evaluation itself is reproducible


def test_subgroups_lighting_comparison_and_sensitivity_are_present(report, frozen):
    model = report["models"][frozen["record"]["selected"]]
    groups = model["subgroup_recall"]
    assert set(groups) == {
        "dark_and_unrecognizable",
        "dark_and_unrecognizable_without_blur",
        "all_unrecognizable",
    }
    assert (
        groups["dark_and_unrecognizable_without_blur"]["total_positive_photos"]
        <= groups["dark_and_unrecognizable"]["total_positive_photos"]
    )
    for group in groups.values():
        assert group["correct_retake"] + group["missed"] == group["total_positive_photos"]
    light = model["lighting"]
    assert (
        light["adequately_lit"]["recognizable_photos"] + light["dim"]["recognizable_photos"]
        == model["decisions"]["recognizable"]
    )
    assert "p_value" in light["fisher_exact"]
    assert (
        model["sensitivity"]["positives_under_2_vote_rule"]
        >= report["holdout"]["positives"]["unrecognizability"]
    )


def test_paired_comparison_between_frozen_pipelines(report, frozen):
    comparison = report["paired_comparisons"][0]
    assert comparison["a"] == frozen["record"]["selected"]
    entry = comparison["targets"]["unrecognizability"]
    assert entry["average_precision_difference"]["resamples"] >= 2000
    assert (
        entry["average_precision_difference"]["low"]
        <= entry["average_precision_difference"]["value"]
        <= entry["average_precision_difference"]["high"]
    )
    assert 0.0 <= entry["mcnemar_on_correctness"]["p_value"] <= 1.0


def test_predictions_file_matches_the_deployed_pipeline_on_real_bytes(report, frozen):
    """The numbers in the report are the numbers the service would return for the same files."""
    from retake_or_read.pipeline import AssessmentPipeline

    cfg, manifest = frozen["cfg"], frozen["manifest"]
    selected = frozen["record"]["selected"]
    predictions = pd.read_csv(cfg.work_dir / "reports" / "holdout" / f"predictions__{selected}.csv")
    pipeline = AssessmentPipeline.from_dir(cfg.bundles_dir / "deployed")
    rows = split_frame(manifest, HOLDOUT)
    for index in (0, 7, 55, 139):
        row = rows.iloc[index]
        assessment = pipeline.assess_bytes(
            cfg.image_path(row["official_split"], row["image_id"]).read_bytes(), validate=False
        )
        saved = predictions.iloc[index]
        assert saved["image_id"] == row["image_id"] and saved["decision"] == assessment.decision
        assert saved["score_unrecognizability"] == pytest.approx(
            assessment.scores["unrecognizability"], rel=1e-12
        )


# Experiments
def test_jpeg_experiment_reports_changes_and_transitions(report, frozen):
    cfg = frozen["cfg"]
    result = run_jpeg_experiment(cfg, frozen["manifest"], workers=2, progress=False)
    model = result["models"][frozen["record"]["selected"]]
    assert list(model["conditions"]) == ["released", "q95", "q75", "q50", "q25"]
    # The released condition is the holdout evaluation itself.
    assert (
        model["conditions"]["released"]["decisions"]["retake_recall"]["numerator"]
        == report["models"][frozen["record"]["selected"]]["decisions"]["retake_recall"]["numerator"]
    )
    for name, change in model["changes"].items():
        table = change["transitions_released_to_variant"]
        assert sum(sum(row.values()) for row in table.values()) == 140
        off_diagonal = sum(v for row, cols in table.items() for col, v in cols.items() if row != col)
        assert off_diagonal == change["decisions_changed"]["numerator"], name
        changed = change["decisions_changed"]  # the primary result for RQ2 comes with its Wilson interval
        assert (
            changed["ci_method"] == "Wilson" and changed["ci_low"] <= changed["value"] <= changed["ci_high"]
        ), name
        assert change["targets"]["unrecognizability"]["average_precision_change"]["resamples"] >= 2000
    assert (
        model["changes"]["q95"]["decisions_changed"]["numerator"]
        <= model["changes"]["q25"]["decisions_changed"]["numerator"] + 5
    )
    assert (
        cfg.work_dir / "reports" / "jpeg" / f"decisions_by_quality__{frozen['record']['selected']}.png"
    ).is_file()


def test_native_experiment_runs_the_ablation(frozen):
    result = run_native_experiment(frozen["cfg"], frozen["manifest"], workers=2, progress=False)
    assert set(result["models"]) == {"native_with_block_feature", "native_without_block_feature"}
    assert len(result["features"]) == 12
    for model in result["models"].values():
        assert list(model["conditions"]) == ["released", "q95", "q75", "q50", "q25"]
    ablation = result["ablation_ap_difference_with_minus_without"]["q25"]["unrecognizability"]
    assert ablation["low"] <= ablation["value"] <= ablation["high"]
    assert (frozen["cfg"].work_dir / "reports" / "native" / "native_freeze.json").is_file()


# Audits
def test_audit_samples_are_blinded_fixed_and_analysable(report, frozen, tmp_path):
    cfg, manifest = frozen["cfg"], frozen["manifest"]
    drawn = audits.sample_compression(cfg, manifest, n=20)
    out = audits.audit_dir(cfg, "compression")
    key = pd.read_csv(out / "key.csv")
    assert (
        drawn["photos"] == 20 and len(key) == 40 and key.groupby("image_id")["session"].nunique().eq(2).all()
    )
    sheets = [
        pd.read_csv(out / f"rating_sheet_session{s}.csv", dtype=str, keep_default_na=False) for s in (1, 2)
    ]
    for sheet in sheets:
        assert list(sheet.columns) == ["item", "file", "recognizable", "notes"] and len(sheet) == 20
        assert not sheet["item"].str.contains("VizWiz").any()  # no photo identifiers, labels or predictions
    with pytest.raises(FileExistsError):
        audits.sample_compression(cfg, manifest, n=20)  # the sample is fixed once drawn

    labels = manifest.set_index("image_id")["unrecognizable"]
    files = []
    for reviewer in (1, 2):
        filled = pd.concat(sheets).merge(key, on="item")
        filled["recognizable"] = np.where(filled["image_id"].map(labels) == 1, "No", "yes")
        if reviewer == 2:
            filled.loc[filled.index[0], "recognizable"] = "maybe?"  # an answer that is not understood
        path = tmp_path / f"reviewer{reviewer}.csv"
        filled[["item", "file", "recognizable", "notes"]].to_csv(path, index=False)
        files.append(path)
    analysis = audits.analyze_compression(cfg, files)
    first = analysis["reviewers"]["reviewer1"]
    assert (
        first["photos_rated_in_both_versions"] == 20
        and first["became_not_recognizable"] == 0
        and first["mcnemar_p_value"] == 1.0
    )
    assert analysis["reviewers"]["reviewer2"]["answers_not_understood"] == ["maybe?"]
    assert analysis["reviewers"]["reviewer2"]["photos_with_a_missing_or_unreadable_rating"] == 1

    lighting = audits.sample_lighting(cfg, manifest, n=30, stratified=True)
    assert lighting["photos"] <= 30 and lighting["darkness_labelled"] >= 1
    light_dir = audits.audit_dir(cfg, "lighting")
    light_key = pd.read_csv(light_dir / "key.csv")
    sheet = pd.read_csv(light_dir / "rating_sheet.csv", dtype=str, keep_default_na=False).merge(
        light_key, on="item"
    )
    sheet["visible_lighting"] = np.where(sheet["darkness_label"] == 1, "dim", "adequate")
    sheet[["item", "file", "visible_lighting", "notes"]].to_csv(tmp_path / "light.csv", index=False)
    light_analysis = audits.analyze_lighting(cfg, [tmp_path / "light.csv"])
    assert light_analysis["reviewers"]["light"]["cohen_kappa_label_vs_review"]["kappa"] == pytest.approx(1.0)

    skin = audits.sample_skin(cfg, manifest, n=60)
    skin_dir = audits.audit_dir(cfg, "skin_tone")
    template = pd.read_csv(skin_dir / "rating_sheet.csv", dtype=str, keep_default_na=False)
    rng = np.random.default_rng(0)
    has_skin, tone = rng.random(len(template)) < 0.5, rng.integers(1, 11, len(template))
    paths = []
    for reviewer in range(3):
        filled = template.copy()
        filled["visible_skin"] = np.where(has_skin, "yes", "no")
        filled["mst"] = np.where(has_skin, np.clip(tone + reviewer - 1, 1, 10).astype(str), "")
        path = tmp_path / f"skin{reviewer}.csv"
        filled.to_csv(path, index=False)
        paths.append(path)
    skin_analysis = audits.analyze_skin(cfg, paths)
    assert skin["photos"] == 60 and skin_analysis["screened_photos"] == 60
    assert skin_analysis["screening_yield"]["gradable_photos_two_or_more_ratings"] == int(has_skin.sum())
    groups = skin_analysis["groups"]
    assert (
        sum(g["eligible_photos"] for g in groups.values())
        == skin_analysis["screening_yield"]["eligible_for_comparison"]
    )
    if min(g["eligible_photos"] for g in groups.values()) < 10:
        assert skin_analysis["status"].startswith("inconclusive") and skin_analysis["fisher_exact"] is None


# Experiment reset and archive
def test_new_experiment_archives_the_freeze_with_a_reason(tmp_path):
    synthetic.generate_dataset(tmp_path / "data", n_train=120, n_val=40, seed=9)
    overrides = synthetic.config_overrides(
        tmp_path / "data", tmp_path / "work", tmp_path / "bundles", CANDIDATES[:1]
    )
    cfg = load_config(None, overrides)
    build_manifest(cfg, workers=2, progress=False)
    manifest = load_manifest(cfg)
    extract_for_candidates(cfg, manifest, cfg.candidates, (FIT, TUNE), workers=2, progress=False)
    train_all(cfg, manifest)
    run_selection(cfg, manifest, skip_latency=True)
    run_thresholds(cfg, manifest)
    run_freeze(cfg, manifest)
    run_holdout_evaluation(cfg, manifest, progress=False)
    with pytest.raises(FreezeError, match="reason"):
        start_new_experiment(cfg, "oops")
    archive = start_new_experiment(cfg, "Switching to the stratified lighting sample")
    note = json.loads((archive / "ARCHIVE_NOTE.json").read_text())
    assert (
        note["holdout_was_read_before_archiving"] is True
        and "not an untouched holdout" in note["consequence"]
    )
    assert (
        not record_path(cfg).exists()
        and (archive / "freeze_record.json").is_file()
        and (archive / "reports").is_dir()
    )
    shutil.rmtree(tmp_path / "work")


# SRS 1.6: unseen test sets and API baselines
@pytest.fixture(scope="module")
def external(report, frozen):
    """The frozen model on synthetic stand-ins for VizWiz-VQA-Grounding and VizWiz-Classification."""
    from retake_or_read.research.external import run_external_evaluation

    root = frozen["root"]
    planted = synthetic.generate_external(
        root / "external", n_grounding=40, n_classification=40, seed=12, overlap_from=root / "data"
    )
    overrides = synthetic.config_overrides(root / "data", root / "work", root / "bundles", CANDIDATES)
    overrides["selection"] = {"ap_tolerance": 0.005, "latency_images": 12, "latency_warmup": 2}
    overrides["project"] = {"synthetic_data": True}
    overrides["paths"].update(synthetic.external_overrides(root / "external")["paths"])
    cfg = load_config(None, overrides)
    assert cfg.modelling_sha256() == frozen["cfg"].modelling_sha256()  # paths are not part of the freeze
    result = run_external_evaluation(cfg, frozen["manifest"], progress=False)
    return {"cfg": cfg, "report": result, "planted": planted}


def test_dr08_training_photos_are_removed_and_every_unseen_photo_is_scored(external):
    for name in ("grounding", "classification"):
        result = external["report"]["datasets"][name]
        assert result["photos_in_training_manifest_removed"] == len(external["planted"]["overlap"]) == 3
        assert result["photos_scored"] == 40
        predictions = pd.read_csv(
            external["cfg"].work_dir / "reports" / "external" / name / "predictions.csv"
        )
        assert not predictions["image"].isin(external["planted"]["overlap"]).any()
        assert set(predictions["decision"]) <= {"Continue", "Unsure", "Retake"}


def test_mr07_drift_against_the_stored_holdout_predictions_and_proxy_metrics(external, frozen):
    grounding = external["report"]["datasets"]["grounding"]
    drift = grounding["drift_vs_holdout"]
    assert set(drift["scores"]) == set(TARGETS)
    assert all(v["psi"] >= 0 and 0 <= v["jsd"] <= 1 for v in drift["scores"].values())
    assert set(grounding["proxy_metrics"]) == {"unrecognizability", "framing"}
    classification = external["report"]["datasets"]["classification"]
    assert {"blur", "darkness", "framing", "rotation", "unrecognizability"} <= set(
        classification["proxy_metrics"]
    )
    log = [json.loads(line) for line in access_log_path(frozen["cfg"]).read_text().splitlines()]
    assert any(entry["command"] == "external" for entry in log)
    summary = (external["cfg"].work_dir / "reports" / "external" / "summary.md").read_text()
    assert "Synthetic data" in summary and "PSI" in summary


def test_ext08_local_api_baseline_is_paired_with_the_frozen_model(report, frozen):
    pytest.importorskip("skimage")
    from retake_or_read.research.api_baseline import run_api_baseline

    result = run_api_baseline(frozen["cfg"], frozen["manifest"], "local", sample=60, progress=False)
    assert result["photos"] == 60 and result["compared_with"] == frozen["record"]["selected"]
    for target in ("blur", "darkness", "overexposure", "unrecognizability"):
        entry = result["targets"][target]
        assert entry["n"] == 60
        if entry["api_average_precision"] is not None:
            assert "model_minus_api" in entry


def test_cross_validation_compares_models_without_the_holdout(frozen):
    from retake_or_read.research.cv import run_cross_validation

    cfg = frozen["cfg"]
    before = access_log_path(cfg).read_text() if access_log_path(cfg).is_file() else ""
    result = run_cross_validation(
        cfg,
        frozen["manifest"],
        folds=3,
        candidates=["handcrafted_320"],
        models=["logreg_C1", "logreg_C10", "hist_gb"],
        augment=True,
        augment_max=20,
        captions=cfg.raw["paths"]["captions"],
        progress=False,
    )
    assert result["photos"] == len(split_frame(frozen["manifest"], FIT)) + len(
        split_frame(frozen["manifest"], TUNE)
    )
    models = {e["model"] for e in result["summary"]}
    assert models == {"logreg_C1", "logreg_C10", "hist_gb", "logreg_C1+synthetic", "logreg_C1+captions"}
    assert result["captions"]["photos_with_captions"] > 0
    assert result["captions"]["agreement_with_votes"]["kappa"] > 0.3  # the text label tracks the votes
    blur_captions = next(
        e for e in result["summary"] if e["model"] == "logreg_C1+captions" and e["target"] == "blur"
    )
    assert blur_captions["ap_minus_reference"]["mean"] == pytest.approx(0.0)  # only unrecognizability changes
    synthetic_unrec = next(
        e
        for e in result["summary"]
        if e["model"] == "logreg_C1+synthetic" and e["target"] == "unrecognizability"
    )
    assert synthetic_unrec["ap_minus_reference"]["mean"] == pytest.approx(0.0)  # never trained on copies
    table = pd.read_csv(cfg.work_dir / "reports" / "cv" / "fold_metrics.csv")
    assert set(table["fold"]) == {0, 1, 2} and table["roc_auc"].between(0, 1).all()
    assert (cfg.work_dir / "reports" / "cv" / "cv_unrecognizability_ap.png").is_file()
    after = access_log_path(cfg).read_text() if access_log_path(cfg).is_file() else ""
    assert after == before  # the holdout was not read


def test_stress_test_and_explanations_on_the_frozen_bundle(frozen):
    from retake_or_read.research.explain import run_explain
    from retake_or_read.research.stress import run_stress_test

    cfg = frozen["cfg"]
    stress = run_stress_test(cfg, frozen["manifest"], photos=6, progress=False)
    assert set(stress["flaws"]) == {"blur", "darkness", "overexposure", "obstruction", "framing", "rotation"}
    for entry in stress["flaws"].values():
        assert set(entry["flagged_share"]) == {f"{0.1 * i:.1f}" for i in range(11)}
    assert stress["flaws"]["darkness"]["spearman_rho"] > 0.5  # darkening raises the darkness score
    explained = run_explain(cfg, frozen["manifest"], progress=False)
    assert explained["method"].startswith("standardised") and set(explained["coefficients"]) == set(TARGETS)
