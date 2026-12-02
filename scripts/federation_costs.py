#!/usr/bin/env python3
"""Calcula tráfico de red y procesamiento por nodo a partir de ejecuciones completadas."""

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime
from decimal import Decimal
from functools import cache
from pathlib import Path

import numpy as np

FEDERATED = ("federated", "federated-gateways")
MODES = ("local", "centralized", *FEDERATED)
EVALUATIONS = ("validation", "test", "round-candidate", "round-incumbent")
TRAFFIC_COLUMNS = (
    "uplink_array_record_bytes", "downlink_array_record_bytes", "uplink_metric_bytes",
    "downlink_metric_bytes", "uplink_control_bytes", "downlink_control_bytes",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def optional_csv(path):
    return read_csv(path) if path.is_file() else []


def count(row, key):
    value = row.get(key)
    if not value:
        return None
    number = Decimal(value)
    if number < 0 or number != int(number):
        raise ValueError(f"{key} no es un recuento: {value}")
    return int(number)


def total(values):
    values = list(values)
    return None if None in values else sum(values)


def elapsed(rows, key):
    return total(float(row[key]) if row.get(key) else None for row in rows)


def savings(reference, cost):
    if not reference or cost is None:
        return None
    return round(100 * (1 - cost / reference), 6)


def find_runs(root, folds, models):
    if (root / "run.json").is_file():
        if folds:
            raise ValueError("--fold requiere un directorio de backtest o de fold.")
        yield "", root
        return
    directories = [root] if (root / "candidates.json").is_file() else sorted(root.glob("fold_*"))
    for fold in directories:
        if not (fold / "candidates.json").is_file():
            continue
        number = int(fold.name.removeprefix("fold_"))
        if folds and number not in folds:
            continue
        for index, case in enumerate(read_json(fold / "candidates.json"), 1):
            if (case["status"] != "completed" or case["mode"] not in MODES
                    or models and case["model"] not in models):
                continue
            recorded = Path(case["output"])
            local = fold / "runs" / f"case_{index:04d}" / recorded.name
            yield number, local if (local / "run.json").is_file() else recorded


@cache
def source_file(root, station, source_hash):
    # UPCT exports use a station identifier different from their directory name.
    directory = "UPCT" if station == "UPCT_PM25" else station
    paths = sorted(root.joinpath(directory).glob("*.csv"))
    for path in paths:
        if not re.search(r"(?<![A-Za-z0-9])PM25(?![A-Za-z0-9])", path.stem, re.IGNORECASE):
            continue
        with path.open("rb") as file:
            if not source_hash or hashlib.file_digest(file, "sha256").hexdigest() == source_hash:
                return path
    raise ValueError(f"CSV de PM2.5 ausente o distinto del registrado: {root / directory}")


@cache
def csv_prefix_bytes(path, cutoff):
    with path.open("rb") as file:
        header = file.readline()
        if path.parent.name.upper() == "UPCT":
            columns = file.readline()
            header += columns
            date_column = next(
                (i for i, key in enumerate(columns.split(b";")) if key.strip(b' "\r\n') == b"Datetime"),
                None,
            )
            if date_column is None:
                raise ValueError(f"CSV de UPCT sin columna Datetime: {path}")
            separator = b";"
        else:
            date_column, separator = 0, b","
        size = len(header)
        for line in file:
            if not line.strip():
                size += len(line)
                continue
            stamp = line.split(separator, date_column + 1)[date_column].strip(b' "\r\n')
            try:
                date = datetime.fromisoformat(stamp.decode("ascii"))
                if date.tzinfo is not None:
                    raise ValueError("fecha con zona horaria")
            except ValueError as exc:
                raise ValueError(f"Fecha no interpretable para el corte del CSV: {path}") from exc
            if date < cutoff:
                size += len(line)
    return size


@cache
def hourly_bytes(dataset, cutoff):
    with np.load(dataset, allow_pickle=False) as artifact:
        timestamps = artifact["timestamps"]
        end = len(timestamps) if cutoff is None else np.searchsorted(timestamps, cutoff)
        return int(end) * 12  # int64 timestamp + float32 PM2.5, including missing slots


def reference_bytes(manifest, raw_root, prepared_root):
    raw_root = raw_root or Path(manifest.get("raw_root", "data/raw/datos_estaciones_5m"))
    cutoff = (manifest["geometry"].get("test_end")
              if manifest["geometry"].get("split_mode") == "global" else None)
    cutoff = datetime.fromisoformat(cutoff) if cutoff else None
    cutoff_ns = int(np.datetime64(cutoff, "ns").astype("int64")) if cutoff else None
    clients = manifest["clients"]
    try:
        files = [source_file(raw_root, c["station"], c.get("source_sha256")) for c in clients]
        raw = sum(csv_prefix_bytes(path, cutoff) if cutoff else path.stat().st_size for path in files)
    except (OSError, ValueError, IndexError) as exc:
        print(f"Aviso: referencia CSV no disponible: {exc}", file=sys.stderr)
        raw = None
    try:
        datasets = [Path(c["dataset"]) for c in clients]
        if prepared_root:
            datasets = [
                prepared_root.joinpath(*p.parts[-6:])
                if len(p.parts) >= 6 and p.parts[-5].startswith("fold_")
                else prepared_root.joinpath(*p.parts[-4:])
                for p in datasets
            ]
        hourly = sum(hourly_bytes(path, cutoff_ns) for path in datasets)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Aviso: referencia horaria no disponible: {exc}", file=sys.stderr)
        hourly = None
    return raw, hourly


def bytes_per_recipient(record, key, recipients):
    size = count(record, key)
    if size is None or recipients is None:
        return None
    if not recipients or size % recipients:
        raise ValueError(f"{key}={size} incompatible con {recipients} destinatarios.")
    return size // recipients


def deployment_cost(rows, train, recipients, selected, initial, progressive_selection, adaptation):
    """Reconstruct evaluation broadcasts; only train transfers are logged."""
    incoming = {
        r: bytes_per_recipient(row, "downlink-tensor-bytes", recipients) for r, row in train.items()
    }
    states = {0: initial}
    for r, row in train.items():
        if adaptation == "flora" and count(row, "num-examples") != 0:
            states[r] = count(row, "global-state-tensor-bytes")
        else:
            states[r] = incoming[r]
    sizes, test_size = [], None
    for row in rows:
        split, number = row["split"], count(row, "round")
        if split == "round-incumbent":
            size = incoming.get(number)
        elif split == "test" or (split == "validation" and progressive_selection):
            size = states.get(selected)
        else:
            size = states.get(number)
        volume = None if size is None or recipients is None else recipients * size
        sizes.append(volume)
        if split == "test":
            test_size = volume
    return total(sizes), test_size


def named_metrics_bytes(name, keys):
    # Flower's record footprint: eight bytes per numeric scalar plus UTF-8 keys.
    return len(name.encode()) + sum(len(key.encode()) + 8 for key in keys)


def historical_traffic(path, run, rows, station_rows, gateway_rows, up, down, evaluate, secure, nodes, recipients):
    """Reconstruct application payload for runs without a Grid traffic trace."""
    settings, manifest = run["settings"], run["manifest"]
    gateway = run["mode"] == FEDERATED[1]
    stations = len(manifest["clients"])
    progressive = bool(run.get("arrival_protocol", {}).get("period_hours"))
    progressive_selection = any(row["split"] == "round-selection" for row in rows)
    events = [row for row in rows if row["split"] == "train" or row["split"] in EVALUATIONS]
    events += [dict(row, split="round-support") for row in rows if row["split"] == "round-selection"]

    uplink_metrics = 0
    for row in station_rows:
        if secure and row["split"] == "train":
            continue
        excluded = {"round", "split", "station", "mean-mase", "mean-rmsse", "gateway-id"}
        keys = [key for key, value in row.items() if value and key not in excluded]
        name = f"station-{count(row, 'partition-id')}" if gateway else "metrics"
        uplink_metrics += named_metrics_bytes(name, keys)
    for row in gateway_rows:
        if secure and row["split"] == "train":
            continue
        keys = [key for key, value in row.items() if value and key not in {"round", "split", "gateway-id"}]
        uplink_metrics += named_metrics_bytes("metrics", [*keys, "partition-id"])

    support_events = sum(row["split"] == "round-support" for row in events)
    metric_records_present = bool(station_rows and (not gateway or gateway_rows))
    if support_events and gateway and nodes is not None and recipients is not None:
        support = (
            recipients * named_metrics_bytes("metrics", ("partition-id", "num-stations", "can-train"))
            + (nodes - recipients) * named_metrics_bytes("metrics", ("partition-id", "num-stations", "idle-client"))
            + sum(named_metrics_bytes(f"station-{i}", ("partition-id", "num-examples")) for i in range(stations))
        )
        uplink_metrics += support_events * support
    elif support_events and not gateway:
        support = stations * named_metrics_bytes("metrics", ("partition-id", "num-examples", "can-train"))
        uplink_metrics += support_events * support
    elif support_events:
        metric_records_present = False

    original_run = Path(settings["output_dir"]) / path.name if settings.get("output_dir") else path
    log_path = str(original_run / "clients").encode()
    base = len("config") + len("server-round") + 8 + len("log-dir") + len(log_path)
    if gateway or "runtime_selection" in manifest:
        base += len("manifest") + len(settings.get("manifest", "").encode()) + len("partition-id") + 8
    downlink_control = 0
    trained_rounds = sorted(count(row, "round") for row in events if row["split"] == "train")
    for row in events if nodes is not None else ():
        split, number = row["split"], count(row, "round")
        if secure and split == "train":
            continue
        per_node = base
        if split != "train":
            config_split = "round-validation" if split in ("round-candidate", "round-incumbent") else split
            per_node += len("split") + len(config_split)
        if split == "train" and settings.get("strategy") == "fedprox":
            per_node += len("proximal-mu") + 8
        if split == "train" and progressive:
            per_node += len("available-through-ns") + 8
            if not progressive_selection and number > 1:
                per_node += len("available-from-ns") + 8
        if progressive_selection and split in ("train", "round-support"):
            per_node += len("pending-rounds") + 8 * nodes + len("reserved-rounds")
            per_node += 8 * sum(r < number for r in trained_rounds)
        downlink_control += per_node * nodes
        if gateway:
            downlink_control += len("station-partitions") * nodes + 8 * stations

    return {
        "traffic_basis": "historical_secagg_plus_estimate" if secure else "historical_payload_estimate",
        "uplink_array_record_bytes": 0 if secure else up,
        "downlink_array_record_bytes": evaluate if secure else total((down, evaluate)),
        "uplink_metric_bytes": uplink_metrics if metric_records_present else None, "downlink_metric_bytes": 0,
        "uplink_control_bytes": 0, "downlink_control_bytes": downlink_control if nodes is not None else None,
        "secagg_unclassified_uplink_bytes": up if secure else 0,
        "secagg_unclassified_downlink_bytes": down if secure else 0,
        "flower_uplink_messages": None if secure or nodes is None else nodes * len(events),
        "flower_downlink_messages": None if secure or nodes is None else nodes * len(events),
        "flower_train_exchange_wall_seconds": None, "flower_evaluation_exchange_wall_seconds": None,
    }


def recorded_traffic(path):
    rows = read_csv(path)
    result = {
        "traffic_basis": "flower_record_payload", "secagg_unclassified_uplink_bytes": 0,
        "secagg_unclassified_downlink_bytes": 0,
    }
    for direction in ("uplink", "downlink"):
        for record, column in (
            ("arrays", "array_record"), ("metrics", "metric"), ("control", "control"),
        ):
            result[f"{direction}_{column}_bytes"] = total(
                count(row, f"{direction}-{record}-bytes") for row in rows
            )
        result[f"flower_{direction}_messages"] = total(count(row, f"{direction}-messages") for row in rows)
    for label, splits in (("train", ("train",)), ("evaluation", EVALUATIONS + ("round-validation", "round-support"))):
        result[f"flower_{label}_exchange_wall_seconds"] = elapsed(
            [row for row in rows if row["split"] in splits], "exchange-wall-seconds",
        )
    return result


def parallel_train_seconds(node_rows, rounds, nodes):
    per_round = []
    for number in rounds:
        times = [float(row["train-seconds"]) if row.get("train-seconds") else None
                 for row in node_rows if row["split"] == "train" and count(row, "round") == number]
        per_round.append(max(times) if times and len(times) == nodes and None not in times else None)
    return total(per_round)


def dense_macs(model, settings):
    if "inference_macs" in model:
        return model["inference_macs"]
    if model["name"] == "mlp" and model.get("backend") == "neuralforecast" and "hidden_size" in settings:
        hidden = settings["hidden_size"]
        output = model["horizon"] * max(1, len(model.get("quantiles") or []))
        # The pinned NeuralForecast MLP uses two hidden layers of equal width.
        return hidden * (model["context"] + hidden + output)
    return None


def aggregation_ops(train, recipients, parameters, initial, strategy, adaptation, gateway):
    if (strategy not in ("fedavg", "fedprox") or adaptation != "full"
            or not parameters or initial != 4 * parameters):
        return None
    operations = []
    for row in train.values():
        if gateway:
            active = count(row, "active-gateways")
        else:
            idle = count(row, "idle-client")
            active = None if idle is None else recipients - idle
        operations.append(None if active is None else max(0, 2 * active - 1) * parameters)
    return total(operations)


def summarize(path, run, fold, raw, hourly, data_format):
    settings, model = run["settings"], run["model"]
    mode, strategy = run["mode"], settings.get("strategy", "fedavg")
    if mode not in MODES:
        raise ValueError(f"Modo {mode} no comparable; se requiere uno de {', '.join(MODES)}.")
    federated, gateway = mode in FEDERATED, mode == FEDERATED[1]
    stations = len(run["manifest"]["clients"])
    rows = read_csv(path / "round_metrics.csv")
    test, = [row for row in rows if row["split"] == "test"]
    train = {count(row, "round"): row for row in rows if row["split"] == "train"}
    training = train.values()
    evaluation = [row for row in rows if row["split"] in EVALUATIONS]
    selected = count(test, "round")
    secure = federated and strategy == "secagg+"
    adaptation = model.get("adaptation", settings.get("adaptation", "auto"))
    if adaptation == "auto":
        adaptation = "full"
    zero_shot = (
        adaptation == "zero-shot" or model["name"].endswith("-zero-shot")
        or (adaptation == "none" and model["name"] in ("ttm-r3", "flowstate-r1", "patchtst-fm-r2"))
    )
    recipients = count(test, "active-gateways") if gateway else stations
    parameters = max((count(row, "trainable-parameters") or 0 for row in training), default=0)
    steps = total(count(row, "optimizer-steps") for row in training)
    train_seconds = elapsed(training, "train-seconds")
    windows = count(test, "num-examples")
    macs = dense_macs(model, settings)
    chosen_data = raw if data_format == "csv" else hourly
    gateway_data = chosen_data if gateway else 0
    central_data = 0 if federated else chosen_data
    resources = path / "resource_metrics.json"
    wall = read_json(resources).get("wall-seconds") if resources.is_file() else None
    test_seconds = elapsed([test], "evaluation-seconds")
    eval_seconds = elapsed(evaluation, "evaluation-seconds")
    evaluation_windows = total(count(row, "num-examples") for row in evaluation)
    initial = None
    ideal_train = None
    if federated:
        gateway_rows = optional_csv(path / "gateway_metrics.csv") if gateway else []
        station_rows = optional_csv(path / "station_metrics.csv")
        node_rows = gateway_rows if gateway else station_rows
        nodes = count(test, "num-clients") if gateway else stations
        if recipients is None and gateway and (path / "gateway_topology.json").is_file():
            topology = read_json(path / "gateway_topology.json")
            panel = {entry["station"] for entry in run["manifest"]["clients"]}
            recipients = len({entry["gateway_id"] for entry in topology["stations"]
                              if entry["station"] in panel})
        if nodes is None:
            nodes = settings.get("gateway_num_clients")
        if train:
            first = train[min(train)]
            initial = bytes_per_recipient(first, "downlink-tensor-bytes", recipients)
        elif zero_shot:
            initial = 0
        uplink_key = "secagg-uplink-bytes" if secure else "uplink-tensor-bytes"
        downlink_key = "secagg-downlink-bytes" if secure else "downlink-tensor-bytes"
        up, down = (
            total(count(row, key) for row in training) for key in (uplink_key, downlink_key)
        )
        progressive_selection = any(row["split"] == "round-selection" for row in rows)
        evaluate, test_down = deployment_cost(
            evaluation, train, recipients, selected, initial, progressive_selection, adaptation,
        )
        trace = path / "network_metrics.csv"
        traffic = (
            recorded_traffic(trace) if trace.is_file() else historical_traffic(
                path, run, rows, station_rows, gateway_rows, up, down, evaluate, secure, nodes, recipients,
            )
        )
        ideal_train = parallel_train_seconds(node_rows, train, nodes)
    else:
        up, down, evaluate, test_down = 0, 0, 0, 0
        traffic = {
            "traffic_basis": f"{data_format}_ingestion", **dict.fromkeys(TRAFFIC_COLUMNS, 0),
            "secagg_unclassified_uplink_bytes": 0, "secagg_unclassified_downlink_bytes": 0,
            "flower_uplink_messages": 0, "flower_downlink_messages": 0,
            "flower_train_exchange_wall_seconds": None, "flower_evaluation_exchange_wall_seconds": None,
        }
    central_up = total([
        central_data, traffic["secagg_unclassified_uplink_bytes"],
        *(traffic[key] for key in TRAFFIC_COLUMNS if key.startswith("uplink_")),
    ])
    central_down = total([
        traffic["secagg_unclassified_downlink_bytes"],
        *(traffic[key] for key in TRAFFIC_COLUMNS if key.startswith("downlink_")),
    ])
    central_link = total((central_up, central_down))
    all_links = total((central_link, gateway_data))
    return {
        "fold": fold, "mode": mode, "model": model["name"], "adaptation": adaptation,
        "strategy": strategy if federated else None, "seed": settings.get("seed"),
        "lora_rank": (settings.get("lora_rank")
                      if adaptation in {"lora", "ffa-lora", "flora", "lora-fair"} else None),
        "training_loss": settings.get("training_loss"), "device": settings.get("device"),
        "stations": stations, "model_recipients": recipients if federated else None,
        "training_rounds": len(train), "selected_round": selected,
        "initial_model_tensor_bytes": initial,
        "raw_csv_reference_bytes": raw, "hourly_reference_bytes": hourly, "data_format": data_format,
        "station_to_central_data_bytes": central_data, "station_to_gateway_data_bytes": gateway_data,
        **traffic,
        "train_uplink_bytes": None if secure else up, "train_downlink_bytes": down if not secure else None,
        "evaluation_downlink_tensor_bytes": evaluate, "test_downlink_tensor_bytes": test_down,
        "central_uplink_total_bytes": central_up, "central_downlink_total_bytes": central_down,
        "central_link_bytes": central_link, "all_links_bytes": all_links,
        "central_link_savings_pct": savings(chosen_data, central_link),
        "all_links_savings_pct": savings(chosen_data, all_links),
        "savings_vs_csv_pct": savings(raw, central_link),
        "savings_vs_hourly_pct": savings(hourly, central_link),
        "gateway_all_links_with_csv_bytes": total((raw, central_link)) if gateway else None,
        "gateway_all_links_with_hourly_bytes": total((hourly, central_link)) if gateway else None,
        "train_optimizer_steps": steps,
        "train_sampled_windows": total(count(row, "sampled-window-occurrences") for row in training),
        "train_seconds_sum": train_seconds,
        "client_train_seconds_sum": train_seconds if federated else 0,
        "client_train_seconds_ideal_parallel": ideal_train,
        "client_optimizer_steps": steps if federated else 0,
        "central_optimizer_steps": 0 if federated else steps,
        "central_train_seconds": 0 if federated else train_seconds,
        "central_aggregation_seconds": (
            elapsed(training, "server-aggregation-seconds")
            if federated and not secure and train else None
        ),
        "secagg_round_seconds_sum": (
            elapsed(training, "secagg-round-seconds") if secure else None
        ),
        "central_eval_metric_aggregation_seconds": (
            elapsed(evaluation, "server-metric-aggregation-seconds") if federated else None
        ),
        "central_evaluation_seconds_sum": 0 if federated else eval_seconds,
        "client_evaluation_seconds_sum": eval_seconds if federated else 0,
        "central_test_seconds_sum": 0 if federated else test_seconds,
        "client_test_seconds_sum": test_seconds if federated else 0,
        "run_wall_seconds": wall,
        "central_weighted_average_scalar_ops": aggregation_ops(
            train, recipients, parameters, initial, strategy, adaptation, gateway,
        ) if federated else None,
        "test_windows": windows, "test_observed_targets": count(test, "num-targets"),
        "central_test_windows": 0 if federated else windows,
        "client_test_windows": windows if federated else 0,
        "central_evaluation_windows": 0 if federated else evaluation_windows,
        "client_evaluation_windows": evaluation_windows if federated else 0,
        "test_model_macs": windows * macs if macs is not None else None,
        "central_test_model_macs": 0 if federated else (windows * macs if macs is not None else None),
        "gateway_savings_vs_station_pct": None, "gateway_aggregation_ops_savings_vs_station_pct": None,
        "manifest_sha256": run.get("manifest_sha256"), "run_dir": str(path),
    }


def shared_comparison_key(row):
    return tuple(row[key] for key in (
        "fold", "manifest_sha256", "model", "adaptation", "strategy", "seed", "lora_rank",
        "training_loss", "traffic_basis", "data_format",
    ))


def collect(paths, folds, models, raw_root, prepared_root, data_format):
    results, references = [], {}
    for source in paths:
        for fold, path in find_runs(source, folds, models):
            run = read_json(path / "run.json")
            if models and run["model"]["name"] not in models:
                continue
            manifest = run["manifest"]
            key = run.get("manifest_sha256") or json.dumps(manifest, sort_keys=True)
            if key not in references:
                references[key] = reference_bytes(manifest, raw_root, prepared_root)
            try:
                results.append(summarize(path, run, fold, *references[key], data_format))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"Artefactos incompletos o incompatibles en {path}: {exc}") from exc
    if not results:
        raise ValueError("No hay ejecuciones completadas para la selección indicada.")
    stations = {}
    for row in results:
        if row["mode"] == "federated" and row["manifest_sha256"]:
            key = shared_comparison_key(row)
            stations[key] = row if key not in stations else None  # do not pair ambiguous repetitions
    for row in results:
        if row["mode"] == "federated-gateways" and (
            reference := stations.get(shared_comparison_key(row))
        ):
            row["gateway_savings_vs_station_pct"] = savings(
                reference["central_link_bytes"], row["central_link_bytes"],
            )
            row["gateway_aggregation_ops_savings_vs_station_pct"] = savings(
                reference["central_weighted_average_scalar_ops"], row["central_weighted_average_scalar_ops"],
            )
    return results


def write_rows(rows, output):
    writer = csv.DictWriter(output, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="Directorios de backtest, fold o ejecución.")
    parser.add_argument("--fold", type=int, action="append", help="Seleccionar un fold (repetible).")
    parser.add_argument("--model", action="append", help="Seleccionar un modelo (repetible).")
    parser.add_argument("--raw-root", type=Path, help="Ubicación alternativa de los CSV de estación.")
    parser.add_argument("--prepared-root", type=Path, help="Ubicación alternativa a data/backtests.")
    parser.add_argument("--data-format", choices=("csv", "hourly"), default="csv",
                        help="Formato de datos en los enlaces de estación (por defecto, csv).")
    parser.add_argument("--output", type=Path, help="CSV de salida. Por defecto, stdout.")
    args = parser.parse_args()
    try:
        rows = collect(args.paths, args.fold, args.model, args.raw_root, args.prepared_root, args.data_format)
        if args.output:
            with args.output.open("w", newline="", encoding="utf-8") as output:
                write_rows(rows, output)
        else:
            write_rows(rows, sys.stdout)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
