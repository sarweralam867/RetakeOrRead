"""The ``rr`` command, as a user runs it: the whole workflow on generated pictures, and its error messages."""

from __future__ import annotations

import json

import pytest

from retake_or_read import cli
from retake_or_read.bundle import load_bundle

from .conftest import jpeg_bytes

CONFIG = """
project: {{seed: 5, model_version: "0.0.0-cli-test", synthetic_data: true}}
paths:
  annotations: {{train: {data}/annotations/train.json, val: {data}/annotations/val.json}}
  images: {{train: {data}/train, val: {data}/val}}
  work_dir: {root}/work
  bundles_dir: {root}/bundles
expected: {{}}
candidates:
  - {{name: handcrafted_320, extractor: handcrafted, long_edges: [320]}}
  - {{name: handcrafted_480, extractor: handcrafted, long_edges: [480]}}
selection: {{ap_tolerance: 0.005, latency_images: 8, latency_warmup: 2}}
"""


@pytest.fixture(scope="module")
def workflow(tmp_path_factory):
    """`rr synth-data` and `rr run-all`, once for this module."""
    root = tmp_path_factory.mktemp("cli")
    data = root / "data"
    assert cli.main(["synth-data", str(data), "--n-train", "220", "--n-val", "90", "--seed", "3"]) == 0
    config = root / "experiment.yaml"
    config.write_text(CONFIG.format(data=data.as_posix(), root=root.as_posix()), encoding="utf-8")
    code = cli.main(["run-all", "--config", str(config), "--no-progress", "--workers", "2"])
    return {"root": root, "config": str(config), "data": data, "run_all_exit": code}


@pytest.mark.slow
def test_run_all_goes_from_labels_to_a_holdout_report(workflow):
    root = workflow["root"]
    assert workflow["run_all_exit"] == 0
    for produced in (
        "work/manifest/manifest.csv",
        "work/manifest/audit.json",
        "work/eda/eda_report.md",
        "work/selection/selection.md",
        "work/freeze/freeze_record.json",
        "work/reports/holdout/summary.md",
        "work/reports/holdout/metrics.json",
        "bundles/deployed/MANIFEST.json",
    ):
        assert (root / produced).is_file(), produced
    record = json.loads((root / "work/freeze/freeze_record.json").read_text())
    assert (
        load_bundle(root / "bundles/deployed", record["deployed_manifest_sha256"]).model_version
        == "0.0.0-cli-test"
    )
    assert (root / "work/reports/holdout/summary.md").read_text().startswith("> **Synthetic data.**")
    log = [
        json.loads(line) for line in (root / "work/freeze/holdout_access_log.jsonl").read_text().splitlines()
    ]
    assert [entry["command"] for entry in log] == ["evaluate"]  # every read of the holdout is on record


@pytest.mark.slow
def test_the_freeze_is_final_from_the_command_line_too(workflow, capsys):
    assert cli.main(["thresholds", "--config", workflow["config"]]) == 1
    assert cli.main(["freeze", "--config", workflow["config"]]) == 1
    errors = capsys.readouterr().err
    assert errors.count("Error:") == 2 and "Traceback" not in errors
    with pytest.raises(SystemExit):
        cli.main(["new-experiment", "--config", workflow["config"]])  # starting over needs a stated reason


@pytest.mark.slow
def test_experiments_benchmark_and_bundle_check_run_from_the_command_line(workflow, capsys):
    root, config = workflow["root"], workflow["config"]
    assert cli.main(["jpeg", "--config", config, "--no-progress", "--workers", "2"]) == 0
    assert cli.main(["native", "--config", config, "--no-progress", "--workers", "2"]) == 0
    assert (root / "work/reports/jpeg/summary.md").is_file() and (
        root / "work/reports/native/summary.md"
    ).is_file()
    capsys.readouterr()

    assert cli.main(["verify-bundle", str(root / "bundles/deployed")]) == 0
    assert json.loads(capsys.readouterr().out)["model_version"] == "0.0.0-cli-test"

    out = root / "bench"
    assert (
        cli.main(
            [
                "benchmark",
                "--bundle",
                str(root / "bundles/deployed"),
                "--images",
                str(workflow["data"] / "val"),
                "--n",
                "20",
                "--warmup",
                "3",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    # NFR-04 is defined over at least 100 images, so 20 give a timing but no verdict.
    assert (
        result["nfr_04"]["status"] == "not assessed: fewer than 100 images"
        and result["processing"]["p95_ms"] > 0
    )
    assert any(out.iterdir())
    # Check throughput, error rate and per-component timings.
    assert result["throughput_images_per_second"] > 0
    assert result["error_rate"]["denominator"] == 20 and 0 <= result["error_rate"]["value"] <= 1
    assert set(result["stages"]) == {"validate_and_decode", "resize_and_features", "scores_and_decision"}
    assert all(stage["p95_ms"] >= 0 for stage in result["stages"].values())
    assert "Throughput" in (out / "benchmark.md").read_text()
    assert (
        "> **Stand-in model.**" in (out / "benchmark.md").read_text()
    )  # a dry-run bundle is never passed off as real

    # --config is understood on either side of the audit's name.
    assert cli.main(["audit", "sample-lighting", "--config", config, "--n", "20", "--stratified"]) == 0
    assert (root / "work/audits/lighting/PROTOCOL.md").is_file()
    assert cli.main(["audit", "--config", config, "sample-compression", "--n", "10"]) == 0
    assert (root / "work/audits/compression/rating_sheet_session1.csv").is_file()


def test_problems_are_reported_in_one_line_without_a_traceback(tmp_path, capsys, monkeypatch):
    assert cli.main(["verify-bundle", str(tmp_path / "nothing-here")]) == 2
    assert "INVALID: model bundle or its manifest is missing" in capsys.readouterr().err

    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "one.jpg").write_bytes(jpeg_bytes())
    assert (
        cli.main(
            ["benchmark", "--bundle", str(tmp_path / "nothing-here"), "--images", str(tmp_path / "photos")]
        )
        == 1
    )
    message = capsys.readouterr().err
    assert message.strip() == "Error: model bundle or its manifest is missing"

    assert cli.main(["manifest", "--config", str(tmp_path / "missing.yaml")]) == 1
    assert "Error:" in capsys.readouterr().err

    def needs_pandas(args):
        raise ModuleNotFoundError("No module named 'pandas'", name="pandas")

    monkeypatch.setattr(cli, "cmd_train", needs_pandas)
    config = tmp_path / "c.yaml"
    config.write_text("project: {seed: 1}\n", encoding="utf-8")
    assert cli.main(["train", "--config", str(config)]) == 1
    assert 'pip install -e ".[research]"' in capsys.readouterr().err

    def defect(args):
        raise ModuleNotFoundError("No module named 'retake_or_read.missing'", name="retake_or_read.missing")

    monkeypatch.setattr(cli, "cmd_train", defect)
    with pytest.raises(ModuleNotFoundError):
        cli.main(["train", "--config", str(config)])  # a real defect is not hidden behind a friendly message


def test_every_command_has_help(capsys):
    parser = cli.build_parser()
    commands = next(action for action in parser._actions if action.dest == "command").choices
    assert {
        "manifest",
        "eda",
        "extract",
        "train",
        "select",
        "thresholds",
        "freeze",
        "evaluate",
        "jpeg",
        "native",
        "run-all",
        "new-experiment",
        "audit",
        "conditions",
        "benchmark",
        "verify-bundle",
        "demo-bundle",
        "synth-data",
        "external",
        "api-baseline",
        "cv",
        "stress",
        "explain",
        "serve",
    } == set(commands)
    for name in commands:
        with pytest.raises(SystemExit) as stopped:
            cli.main([name, "--help"])
        assert stopped.value.code == 0
    assert "usage: rr" in capsys.readouterr().out
