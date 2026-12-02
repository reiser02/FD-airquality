import csv
import subprocess
import sys
from pathlib import Path

import pytest

from fd_airquality.backtesting import run_backtest
from fd_airquality.settings import RUN_MODES, RunSettings


@pytest.mark.parametrize("strategy", ["fedavg", "secagg+"])
def test_federation_costs_accounts_for_all_links_and_training_nodes(
    single_fold_manifest, in_process_federation, tmp_path, monkeypatch, strategy,
):
    monkeypatch.setattr("fd_airquality.gateways._station_locations", lambda: {
        "station-a": (37.6, -.99), "station-b": (37.61, -.98), "offline": (37.62, -.95),
    })
    settings = RunSettings(
        manifest=str(single_fold_manifest), output_dir=str(tmp_path / "runs"),
        mlflow_tracking_uri="disabled", gateway_num_clients=3,
        local_epochs=1, num_server_rounds=1, arrival_period_hours=0, batch_size=32,
    )
    output = run_backtest(settings, ["autoencoder-tiny"], RUN_MODES, strategies=[strategy])
    script = Path(__file__).resolve().parents[1] / "scripts" / "federation_costs.py"
    result = subprocess.run(
        [sys.executable, str(script), str(output), "--data-format", "hourly"],
        text=True, capture_output=True, check=True,
    )
    rows = {row["mode"]: row for row in csv.DictReader(result.stdout.splitlines())}
    assert tuple(rows) == RUN_MODES
    for mode, row in rows.items():
        central, whole = (int(row[key]) for key in ("central_link_bytes", "all_links_bytes"))
        data = int(row["hourly_reference_bytes"])
        if mode in {"local", "centralized"}:
            assert central == whole == data
            assert float(row["central_train_seconds"]) > 0
            assert float(row["central_test_seconds_sum"]) > 0
            continue
        assert row["traffic_basis"] == "flower_record_payload"
        assert int(row["uplink_metric_bytes"]) > 0
        assert int(row["downlink_control_bytes"]) > 0
        assert int(row["downlink_array_record_bytes"]) > 0
        assert whole - central == (data if mode == "federated-gateways" else 0)
        assert central == sum(int(row[key]) for key in (
            "uplink_array_record_bytes", "downlink_array_record_bytes",
            "uplink_metric_bytes", "downlink_metric_bytes",
            "uplink_control_bytes", "downlink_control_bytes",
        ))
        assert float(row["central_train_seconds"]) == 0
        assert 0 < float(row["client_train_seconds_ideal_parallel"]) <= float(row["client_train_seconds_sum"])
        assert float(row["client_test_seconds_sum"]) > 0
