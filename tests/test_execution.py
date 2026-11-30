import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

from fd_airquality.backtesting import build_candidate_matrix
from fd_airquality.cli import main
from fd_airquality.execution import execute_plan, usable_gpu_slots
from fd_airquality.processes import ProcessRunner
from fd_airquality.run_logging import RunLogging
from fd_airquality.settings import RunSettings


def candidate(model, mode):
    return {"model": model, "mode": mode, "adaptation": "auto",
            "strategy": "fedavg", "seed": 42, "lora_rank": 4}


def result(root, index, device="cuda"):
    path = root / f"result-{index}"
    path.mkdir()
    (path / "run.json").write_text(json.dumps({"settings": {"device": device}}))
    return path


def test_matrix_groups_modes_in_requested_order():
    modes = ["local", "centralized", "federated", "federated-gateways"]
    matrix = build_candidate_matrix(["mlp", "ttm-r3"], modes, ["lora", "ffa-lora"])
    assert list(dict.fromkeys(case["mode"] for case in matrix)) == modes
    assert [modes.index(case["mode"]) for case in matrix] == sorted(modes.index(case["mode"]) for case in matrix)


def test_parallel_candidates_have_exclusive_gpu_slots_and_mode_barriers(tmp_path, monkeypatch):
    monkeypatch.setattr("fd_airquality.execution.usable_gpu_slots", lambda _: ["3", "7"])
    modes = ["local", "centralized", "federated", "federated-gateways"]
    plan = [candidate(model, mode) for mode in modes for model in ("mlp", "autoencoder")]
    active, seen, barrier = {}, [], threading.Barrier(2)
    lock = threading.Lock()
    original_visible = os.environ.get("CUDA_VISIBLE_DEVICES")

    def parallel(settings, mode, gpu, log_path, runner):
        with lock:
            assert gpu not in active
            assert not active or set(active.values()) == {mode}
            active[gpu] = mode
            seen.append((mode, gpu))
            assert json.loads((tmp_path / "candidates.json").read_text())
        barrier.wait(timeout=10)
        with lock:
            del active[gpu]
        return result(tmp_path, f"{mode}-{settings.model}")

    launches = []

    def launch(settings, dry_run):
        assert not active
        launches.append((settings.device, dry_run))
        seen.append((settings.federation_mode, "Ray"))
        return result(tmp_path, f"{settings.federation_mode}-{settings.model}")

    monkeypatch.setattr("fd_airquality.execution._candidate_process", parallel)
    with RunLogging(tmp_path, "test", stream=StringIO()) as log:
        paths = execute_plan(RunSettings(device="cuda"), plan, tmp_path,
                             max_parallel_models=None, baseline=lambda *_: pytest.fail("GPU case ran inline"),
                             launch=launch, progress_log=log)
    assert len(paths) == 8
    assert [mode for mode, _ in seen] == [mode for mode in modes for _ in range(2)]
    assert launches == [("cuda", False)] * 4
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == original_visible
    rows = json.loads((tmp_path / "candidates.json").read_text())
    assert all(row["status"] == "completed" for row in rows)
    assert {row["gpu"] for row in rows if row["mode"] in {"local", "centralized"}} == {"3", "7"}


def test_concurrency_cap_limits_non_federated_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr("fd_airquality.execution.usable_gpu_slots", lambda _: ["0", "1"])
    seen = []

    def parallel(settings, mode, gpu, *args):
        seen.append(gpu)
        return result(tmp_path, len(seen))

    monkeypatch.setattr("fd_airquality.execution._candidate_process", parallel)
    plan = [candidate(name, "local") for name in ("mlp", "autoencoder", "nlinear")]
    with RunLogging(tmp_path, "test", stream=StringIO()) as log:
        execute_plan(RunSettings(device="cuda"), plan, tmp_path,
                     max_parallel_models=1, baseline=None, launch=None, progress_log=log)
    assert seen == ["0", "0", "0"]


def test_cuda_fallback_keeps_cpu_cases_sequential(tmp_path, monkeypatch):
    monkeypatch.setattr("fd_airquality.execution.usable_gpu_slots", lambda _: [])
    called = []

    def baseline(settings, mode):
        called.append((settings.device, mode))
        return result(tmp_path, len(called), "cpu")

    def launch(settings, dry_run):
        assert settings.device == "cpu"
        return baseline(settings, "federated")

    plan = [candidate("mlp", mode) for mode in ("local", "centralized", "federated")]
    with RunLogging(tmp_path, "test", stream=StringIO()) as log:
        execute_plan(RunSettings(device="cuda"), plan, tmp_path,
                     max_parallel_models=2, baseline=baseline, launch=launch, progress_log=log)
    assert called == [("cpu", mode) for mode in ("local", "centralized", "federated")]


def test_failure_cancels_running_and_future_candidates_and_stops_at_mode_barrier(tmp_path, monkeypatch):
    monkeypatch.setattr("fd_airquality.execution.usable_gpu_slots", lambda _: ["0", "1"])
    ready, stopped = threading.Barrier(2), threading.Event()
    original = ProcessRunner.cancel

    def cancel(self):
        original(self)
        stopped.set()

    def parallel(settings, mode, gpu, *args):
        assert mode == "local"
        ready.wait(timeout=10)
        if gpu == "0":
            raise RuntimeError("candidate failed")
        assert stopped.wait(timeout=10)
        return result(tmp_path, "cancelled")

    monkeypatch.setattr(ProcessRunner, "cancel", cancel)
    monkeypatch.setattr("fd_airquality.execution._candidate_process", parallel)
    plan = [candidate("mlp", "local"), candidate("autoencoder", "local"), candidate("mlp", "centralized")]
    with (pytest.raises(RuntimeError, match="candidate failed"),
          RunLogging(tmp_path, "test", stream=StringIO()) as log):
        execute_plan(RunSettings(device="cuda"), plan, tmp_path,
                     max_parallel_models=None, baseline=None, launch=None, progress_log=log)
    rows = json.loads((tmp_path / "candidates.json").read_text())
    assert [row["status"] for row in rows] == ["failed", "cancelled", "cancelled"]
    assert "RuntimeError: candidate failed" in (tmp_path / "run.log").read_text()


def test_cancellation_allows_child_to_flush_logs_and_close_mlflow_as_failed(prepared, tmp_path, mlflow_uri):
    from mlflow import MlflowClient

    path, _ = prepared
    settings = RunSettings(manifest=str(path), output_dir=str(tmp_path / "cancelled-runs"),
                           num_server_rounds=1, mlflow_tracking_uri=mlflow_uri)
    script = (
        "import time\n"
        "import fd_airquality.baselines as baseline\n"
        "from fd_airquality.settings import RunSettings\n"
        "def train(*args, **kwargs):\n"
        "    print('TRAIN_READY', flush=True)\n"
        "    time.sleep(30)\n"
        "baseline.train_local = train\n"
        f"baseline.run_baseline(RunSettings(**{settings.__dict__!r}), 'centralized')\n"
    )
    runner = ProcessRunner()

    def on_line(line):
        if "TRAIN_READY" in line:
            runner.cancel()

    with pytest.raises(subprocess.CalledProcessError):
        runner.stream([sys.executable, "-u", "-c", script], os.environ.copy(),
                      tmp_path / "cancelled.log", "cancel-test", on_line=on_line)
    run, = (tmp_path / "cancelled-runs").glob("*/mlflow.json")
    metadata = json.loads(run.read_text())
    assert MlflowClient(tracking_uri=mlflow_uri).get_run(metadata["run_id"]).info.status == "FAILED"
    assert "Run interrupted" in run.with_name("run.log").read_text()


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_concurrency_is_rejected(tmp_path, limit):
    with pytest.raises(ValueError, match="max-parallel-models"):
        execute_plan(RunSettings(), [], tmp_path,
                     max_parallel_models=limit, baseline=None, launch=None, progress_log=None)


def test_cpu_does_not_probe_gpus(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CPU must not probe CUDA"))
    assert usable_gpu_slots("cpu") == []


def test_gpu_slots_probe_each_visible_device_and_preserve_physical_mapping(monkeypatch):
    import torch

    current = []

    @contextmanager
    def device(index):
        current.append(index)
        try:
            yield
        finally:
            current.pop()

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A,GPU-B")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr("fd_airquality.execution.resolve_device",
                        lambda _: torch.device("cuda" if current[-1] == 1 else "cpu"))
    assert usable_gpu_slots("cuda") == ["GPU-B"]


def test_single_fold_backtest_cli_keeps_the_matrix_and_uses_isolated_processes(
    temporal_family, tmp_path, monkeypatch, mlflow_uri,
):
    from mlflow import MlflowClient

    from fd_airquality.configuration import INTERNAL_FOLD_FIELDS
    from fd_airquality.data import read_manifest
    from fd_airquality.tracking import backtest_tags

    raw, geometry = temporal_family
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "experiment.toml"
    data_options = "\n".join(
        f"{key.replace('_', '-')} = {json.dumps(value)}"
        for key, value in asdict(geometry).items() if value is not None and key not in INTERNAL_FOLD_FIELDS
    )
    config.write_text(
        f'[prepare-backtest]\nraw-root = "{raw}"\n{data_options}\n'
        'folds = 1\nvalidation-hours = 24\ntest-hours = 48\nmin-stations = 2\n'
        f'[run]\nnum-server-rounds = 1\nhidden-size = 8\nmlflow-tracking-uri = "{mlflow_uri}"\n'
        '[backtest]\noutput-dir = "matrix"\nmodels = ["mlp", "autoencoder"]\n'
        'modes = ["local", "centralized"]\nseeds = [23]\n'
    )
    main(["prepare-backtest", "--config", str(config)])
    family, = (tmp_path / "data" / "backtests").glob("*/backtest_manifest.json")
    family_data = json.loads(family.read_text())
    assert family_data["calendar_end"] == "2025-01-21 00:00:00"
    assert (family_data["station_selection"], family_data["min_stations"]) == ("all", 2)
    assert (family_data["validation_hours"], family_data["test_hours"]) == (24, 48)
    fold, = family_data["folds"]
    manifest = read_manifest(fold["manifest"])
    count = len(manifest["clients"])
    client = MlflowClient(tracking_uri=mlflow_uri)
    historical = (tmp_path / "matrix" / "backtest_20261126_194845" / "mlflow-artifacts").as_uri()
    old_experiment = client.create_experiment("fd-airquality", artifact_location=historical)
    # Both logical slots hide CUDA but have distinct values; check propagation to the children.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr("fd_airquality.execution.usable_gpu_slots", lambda _: ["", "-1,-1"])
    main(["backtest", "--config", str(config)])
    backtest, = (tmp_path / "matrix").glob("backtest_*")
    completed, = json.loads((backtest / "backtest.json").read_text())["results"]
    assert (completed["fold"], completed["status"]) == (1, "completed")
    log = (backtest / "backtest.log").read_text()
    assert "Iniciando fold 1 (1/1)" in log and "Fold 1 completado (1/1)" in log
    assert "Estaciones en el panel común: 2" in log
    root = backtest / "fold_001"
    output = root / "comparison"
    assert completed["comparison"] == str(output)
    rows = json.loads((root / "candidates.json").read_text())
    assert len(rows) == 4 and all(row["status"] == "completed" for row in rows)
    assert {row["gpu"] for row in rows} == {"", "-1,-1"}
    comparison = pd.read_csv(output / "comparison.csv")
    assert len(comparison) == len(rows)
    assert set(zip(comparison["model"], comparison["mode"], strict=True)) == {
        (row["model"], row["mode"]) for row in rows
    }
    assert comparison["num-clients"].eq(count).all()
    assert comparison["seed"].eq(23).all()
    temporal = pd.read_csv(backtest / "temporal_comparison.csv")
    assert temporal["fold"].eq(1).all()
    pd.testing.assert_frame_equal(temporal[comparison.columns], comparison)
    means = pd.read_csv(backtest / "cv_fold_mean.csv")
    keys = ["model", "mode", "seed"]
    assert means["num-folds"].eq(1).all()
    assert comparison.set_index(keys)["macro-mase"].to_dict() == pytest.approx(
        means.set_index(keys)["macro-mase"].to_dict(),
    )
    assert not list(output.glob("station_*"))
    for row in rows:
        run = Path(row["output"])
        metadata = json.loads((run / "run.json").read_text())
        assert metadata["execution"]["pid"] != os.getpid()
        assert metadata["execution"]["cuda_visible_devices"] == row["gpu"]
        assert metadata["settings"]["hidden_size"] == 8
        assert metadata["settings"]["device"] == "cpu"
        assert metadata["settings"]["model"] == row["model"]
        assert metadata["mode"] == row["mode"]
        assert json.loads((run / "test_metrics.json").read_text())["test"]["num-clients"] == count
        assert "epoch=1/1" in Path(row["log"]).read_text()
        assert "Run completed" in (run / "run.log").read_text()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    fold_log = (root / "fold.log").read_text()
    assert "mode-completed" in fold_log and "mode-completed" not in log
    assert "epoch=1/1" not in fold_log and "epoch=1/1" not in log
    assert len(list(backtest.rglob("*best_model.pt"))) == 2 * (count + 1)
    assert not list(backtest.rglob("*last_model.pt"))

    assert client.get_experiment(old_experiment).artifact_location == historical
    experiment = client.get_experiment_by_name("fd-airquality-backtests")
    assert experiment.artifact_location == (tmp_path / "mlflow-artifacts").as_uri()
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == len(rows)
    assert all(run.info.status == "FINISHED" for run in runs)
    label = backtest_tags(root / "runs" / "case_0001", manifest["pollutant"])["backtest"]
    assert {run.data.tags["backtest"] for run in runs} == {label}
    assert {run.data.tags["fold"] for run in runs} == {"1"}
    assert len({run.data.tags["candidate"] for run in runs}) == len(rows)
    assert all("case_" not in run.info.run_name and run.info.run_name.endswith(f"{label} | fold 1") for run in runs)
    filtered = client.search_runs([experiment.experiment_id], filter_string=f"tags.backtest = '{label}'")
    assert {run.info.run_id for run in filtered} == {run.info.run_id for run in runs}
    for run in runs:
        artifacts = {artifact.path for artifact in client.list_artifacts(run.info.run_id)}
        assert "run.log" in artifacts and "checkpoints" not in artifacts
        assert "test/macro-mase" in run.data.metrics
