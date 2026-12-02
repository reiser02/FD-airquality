"""Flower Message API client; only this layer opens station-local artifacts."""

import gc
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from torch.utils.data import ConcatDataset

from fd_airquality.arrival import (
    arrival_metrics,
    audit_normalization,
    normalization_artifact,
    pending_training_view,
    round_epoch_limit,
    round_scoring_data,
    round_validation_view,
    training_view,
)
from fd_airquality.artifacts import source_fingerprints
from fd_airquality.calibration import calibration_options, validation_view
from fd_airquality.data import WindowDataset, load_client_data
from fd_airquality.federated_adapters import tensor_bytes
from fd_airquality.models import is_zero_shot, load_shared_state, shared_state
from fd_airquality.run_logging import RunLogging, progress_context, report_progress, run_label
from fd_airquality.secure_aggregation import secure_client_train
from fd_airquality.settings import GATEWAY_MODE, SECAGG_PLUS, RunSettings
from fd_airquality.task import configure_torch, evaluate_local, make_model, train_local
from fd_airquality.training_control import controls_enabled


def _local_task(message: Message, context: Context, training: bool) -> Message:
    settings = RunSettings.from_mapping(context.run_config)
    config = message.content["config"]
    if "manifest" in config:
        settings = replace(settings, manifest=str(config["manifest"]))
    partition = int(config["partition-id"] if "partition-id" in config else context.node_config["partition-id"])
    logs = (RunLogging(Path(config["log-dir"]), run_label(settings, settings.federation_mode) + f" partition={partition}",
                       filename=f"client_{partition:03d}.log", level=settings.log_level,
                       heartbeat_seconds=settings.heartbeat_seconds) if "log-dir" in config else nullcontext())
    with logs, progress_context(partition=partition, round=config.get("server-round", 0)):
        report_progress("client", f"training={training}")
        return _execute_task(message, settings, partition, training)


def _execute_task(message, settings, partition, training):
    config = message.content["config"]
    gateway = settings.federation_mode == GATEWAY_MODE
    members = config["station-partitions"] if gateway else [partition]
    split = "train" if training else str(config.get("split", "validation"))
    if not training and split not in {"validation", "test", "round-support", "round-validation"}:
        raise ValueError(f"Split no permitido: {split}")
    if not members:
        metrics = _idle_training() if training else {}
        metrics.update({"partition-id": partition, "num-stations": 0, "idle-client": 1})
        if training:
            metrics.update({"uplink-tensor-bytes": 0, "downlink-tensor-bytes": 0,
                            "candidate-windows": 0, "availability-excluded-windows": 0,
                             "round-validation-excluded-windows": 0, "round-validation-windows": 0,
                            "round-scoring-windows": 0, "arrival-unobserved-windows": 0})
        return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=message)
    log_dir = Path(config["log-dir"]) if "log-dir" in config else None
    artifacts = []
    for station in members:
        manifest, artifact = load_client_data(settings.manifest, station)
        if not artifacts and source_fingerprints() != manifest["preparation_sources"]:
            raise ValueError("Cambió el código local de preparación; vuelve a ejecutar prepare.")
        progressive = (settings.arrival_period_hours and not is_zero_shot(settings)
                       and manifest["geometry"].get("split_mode") == "global")
        artifact = normalization_artifact(artifact, manifest["geometry"], settings,
                                          reserve_round_validation=progressive)
        audit_normalization(artifact, settings, station, log_dir)
        artifacts.append(artifact)
    geometry = manifest["geometry"]
    round_number = int(config.get("server-round", 0))
    if split == "round-support":
        views, _, scoring = _progressive_data(artifacts, geometry, settings, config, partition)
        rows = [{"num-examples": len(dataset) if dataset is not None else 0} for dataset, _ in scoring]
        content = RecordDict()
        metrics = {"can-train": int(any(len(view) for view in views) and any(row["num-examples"] for row in rows))}
        return _station_reply(message, content, metrics if gateway else metrics | rows[0], rows, members,
                              partition, gateway)
    seed = settings.seed + 100_003 * round_number + partition
    device = configure_torch(settings, seed)
    model = None
    try:
        model = make_model(geometry, settings)
        initial = message.content["arrays"].to_torch_state_dict()
        load_shared_state(model, initial)
        downlink_bytes = tensor_bytes(initial) if training else 0
        del initial
        # Upstream constructors seed their initialization. Restore the round/client
        # RNG for any stochastic training layers, independently of model loading.
        configure_torch(settings, seed)
        if training:
            metrics, rows = _fit_client(model, geometry, settings, device, seed, config, artifacts, partition)
            content = RecordDict()
            if metrics["num-examples"] or (not gateway and "pending-rounds" not in config):
                state = {key: value.detach().cpu() for key, value in shared_state(model).items()
                         if not key.startswith("history.")}
                content["arrays"] = ArrayRecord(state)
                metrics["uplink-tensor-bytes"] = tensor_bytes(state)
            else:
                metrics["uplink-tensor-bytes"] = 0
            metrics["downlink-tensor-bytes"] = downlink_bytes
        elif split == "round-validation":
            rows = []
            for artifact in artifacts:
                current = training_view(artifact, geometry, settings, round_number, reserve_validation=True)
                dataset, scoring = round_scoring_data(artifact, geometry, settings, current)
                if dataset is None:
                    rows.append({"num-examples": 0, "num-targets": 0})
                else:
                    started = perf_counter()
                    result = evaluate_local(model, dataset, settings, device, scoring, geometry["seasonality"])
                    rows.append(result | {"evaluation-seconds": perf_counter() - started})
            metrics, content = ({} if gateway else rows[0]), RecordDict()
        else:
            rows = []
            for station, artifact in zip(members, artifacts, strict=True):
                dataset = (validation_view(artifact, geometry, settings) if split == "validation" else
                           WindowDataset(artifact, "test", geometry["context"], geometry["horizon"]))
                started = perf_counter()
                options = (calibration_options(
                    model, artifact, geometry, manifest["clients"][station], settings, device,
                    log_dir, station,
                ) if split == "test" else {})
                result = evaluate_local(model, dataset, settings, device, artifact,
                                        geometry["seasonality"], **options)
                rows.append(result | {"evaluation-seconds": perf_counter() - started})
            metrics = {} if gateway else rows[0]
            content = RecordDict()
        return _station_reply(message, content, metrics, rows, members, partition, gateway)
    finally:
        # Ray reuses actors. Offload even if an error's traceback still owns the
        # model; otherwise collect PatchTST's bound-method cycle before empty_cache.
        if device.type == "cuda":
            try:
                if model is not None:
                    model.to("cpu")
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
                report_progress("cuda-cleanup", f"allocated_mib={torch.cuda.memory_allocated(device) / 1024**2:.1f} "
                                f"reserved_mib={torch.cuda.memory_reserved(device) / 1024**2:.1f}")


def _station_reply(message, content, metrics, rows, members, partition, gateway):
    if gateway:
        metrics["num-stations"] = len(members)
        for station, row in zip(members, rows, strict=True):
            content[f"station-{station}"] = MetricRecord(row | {"partition-id": station})
    metrics["partition-id"] = partition
    content["metrics"] = MetricRecord(metrics)
    return Message(content=content, reply_to=message)


def _idle_training() -> dict:
    return {
        "num-examples": 0, "num-targets": 0, "train-mse-normalized": 0.,
        "train-seconds": 0., "optimizer-steps": 0,
        "admissible-windows": 0, "unique-training-windows": 0,
        "selected-target-occurrences": 0, "padded-context-slots": 0, "padded-target-slots": 0,
        "epochs-completed": 0, "early-stopped": 0, "learning-rate-reductions": 0,
        "sampled-window-occurrences": 0, "sampled-target-occurrences": 0,
        "replacement-window-occurrences": 0,
    }


def _progressive_data(artifacts, geometry, settings, config, partition):
    first_round = config["pending-rounds"][partition]
    views, current = zip(*(pending_training_view(
        artifact, geometry, settings, first_round, config["server-round"], config["reserved-rounds"],
    ) for artifact in artifacts), strict=True)
    scoring = [round_scoring_data(artifact, geometry, settings, block)
               for artifact, block in zip(artifacts, current, strict=True)]
    return views, current, scoring


def _fit_client(model, geometry, settings, device, seed, config, artifacts, partition):
    gateway = settings.federation_mode == GATEWAY_MODE
    round_number = int(config.get("server-round", 0))
    update = replace(settings, local_epochs=round_epoch_limit(geometry, settings, round_number))
    progressive = "pending-rounds" in config
    if progressive:
        views, current, scoring = _progressive_data(artifacts, geometry, settings, config, partition)
        validation = [dataset for dataset, _ in scoring if dataset is not None]
        diagnostics = [arrival_metrics(view, block) for view, block in zip(views, current, strict=True)]
        for diagnostic, (held_out, _) in zip(diagnostics, scoring, strict=True):
            diagnostic["round-scoring-windows"] = len(held_out) if held_out is not None else 0
    else:
        views = [training_view(artifact, geometry, settings, round_number) for artifact in artifacts]
        validation = [held_out for artifact, view in zip(artifacts, views, strict=True)
                      if controls_enabled(update) and len(view)
                      and (held_out := round_validation_view(artifact, geometry, settings, view)) is not None]
        diagnostics = [arrival_metrics(view) for view in views]
    dataset = ConcatDataset(views) if gateway else views[0]
    rows, options = [], {}
    active = bool(len(dataset) and validation) if progressive else bool(len(dataset))
    if active and controls_enabled(update) and validation:
        options["validation_data"] = ConcatDataset(validation) if gateway else validation[0]
    if gateway:
        options["group_metrics"] = rows
    metrics = train_local(
        model, dataset, update, device, seed, proximal_mu=float(config.get("proximal-mu", 0.0)),
        max_train_windows=geometry.get("max_train_windows"), **options,
    ) if active else _idle_training()
    for diagnostic in diagnostics:
        if config.get("available-through-ns") != diagnostic.get("available-through-ns"):
            raise ValueError("El reloj de llegada del cliente no coincide con el del servidor.")
        if not progressive and config.get("available-from-ns") != diagnostic.get("available-from-ns"):
            raise ValueError("El bloque de llegada del cliente no coincide con el del servidor.")
    metrics["idle-client"] = int(not active)
    if gateway:
        if not rows:
            rows = [_idle_training() for _ in views]
        for row, diagnostic in zip(rows, diagnostics, strict=True):
            row.update(diagnostic)
        for key in ("candidate-windows", "availability-excluded-windows", "round-validation-windows",
                     "round-validation-excluded-windows", "arrival-unobserved-windows", "round-scoring-windows"):
            metrics[key] = sum(row.get(key, 0) for row in diagnostics)
    else:
        metrics.update(diagnostics[0])
    return metrics, rows


def build_client_app(run_config: dict | None = None) -> ClientApp:
    app = ClientApp()

    def fit(message: Message, context: Context) -> Message:
        return _local_task(message, context, training=True)

    @app.train()
    def train(message: Message, context: Context) -> Message:
        if run_config is not None:
            context.run_config.update(run_config)
        if context.run_config.get("strategy") == SECAGG_PLUS:
            return secure_client_train(message, context, fit)
        return fit(message, context)

    @app.evaluate()
    def evaluate(message: Message, context: Context) -> Message:
        if run_config is not None:
            context.run_config.update(run_config)
        return _local_task(message, context, training=False)

    return app


app = build_client_app()
