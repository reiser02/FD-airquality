"""Bridge Flower 1.40's SecAgg+ workflow to the application's Message API training."""

from copy import copy
from time import perf_counter

import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.client.mod import secaggplus_mod
from flwr.common import Code, FitIns, FitRes, Status
from flwr.common.secure_aggregation.secaggplus_constants import RECORD_KEY_CONFIGS, Key, Stage
from flwr.compat.common.recorddict_compat import arrayrecord_to_parameters, fitres_to_recorddict
from flwr.server.compat.grid_client_proxy import GridClientProxy
from flwr.server.compat.legacy_context import LegacyContext
from flwr.server.strategy import FedAvg
from flwr.server.workflow import SecAggPlusWorkflow
from flwr.server.workflow.constant import MAIN_CONFIGS_RECORD, MAIN_PARAMS_RECORD
from flwr.server.workflow.constant import Key as WorkflowKey

_WEIGHT_SCALE = 2**16
_QUANTIZATION_RANGE = 2**22
_MODULUS_RANGE = 2**32


def _record_bytes(record) -> int:
    if not isinstance(record, ConfigRecord):
        return record.count_bytes()
    # Flower 1.40's count_bytes raises for empty strings and lists used by SecAgg+.
    size = 0
    for key, value in record.items():
        size += len(key.encode())
        for item in value if isinstance(value, list) else (value,):
            if isinstance(item, str):
                size += len(item.encode())
            elif isinstance(item, bytes):
                size += len(item)
            else:
                size += 1 if isinstance(item, bool) else 8
    return size


def validate_secure_panel(participants: int) -> None:
    if participants < 2:
        raise ValueError("SecAgg+ requiere al menos dos clientes con estaciones en el panel efectivo.")


def secure_client_train(message, context, train):
    """Run local training inside Flower's masking modifier; only its reply leaves the client."""
    if RECORD_KEY_CONFIGS not in message.content:
        raise ValueError("Un cliente SecAgg+ solo admite entrenamiento enmascarado.")

    def fit(request, client_context):
        reply = train(request, client_context)
        metrics = reply.content["metrics"]
        config = request.content["config"]
        weight = round(metrics[config["secagg-weight-key"]] * _WEIGHT_SCALE)
        max_weight = config["secagg-max-weight"]
        if (not 0 <= weight <= max_weight or bool(weight) != bool(metrics["num-examples"])
                or weight and not round(weight * _QUANTIZATION_RANGE / max_weight)):
            raise ValueError("Peso de entrenamiento incompatible con la cuantización de SecAgg+.")

        initial = request.content["arrays"]
        if weight:
            updated = reply.content["arrays"]
            if updated.keys() != initial.keys():
                raise ValueError("El estado local SecAgg+ no coincide con el modelo global.")
            # Legacy Parameters use order rather than names. Use the same order on every client.
            ordered = ArrayRecord({key: updated[key] for key in initial})
            for key, array in ordered.items():
                values = array.numpy()
                if (array.shape != initial[key].shape or array.dtype != initial[key].dtype
                        or not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all()):
                    raise ValueError(f"Tensores locales inválidos para SecAgg+: {key}.")
        else:
            # Idle clients exchange masks but contribute zero to the weighted average.
            ordered = initial
        result = FitRes(Status(Code.OK, ""), arrayrecord_to_parameters(ordered, keep_input=True),
                        weight, {})
        content = fitres_to_recorddict(result, keep_input=True)
        content.update(reply.content.metric_records)
        return Message(content, reply_to=request)

    return secaggplus_mod(message, context, fit)


class _WorkflowStrategy(FedAvg):
    """Give Flower the preselected nodes and keep its already-aggregated result."""

    def configure_fit(self, server_round, parameters, client_manager):
        return [(client, FitIns(parameters, {})) for client in client_manager.all().values()]

    def aggregate_fit(self, server_round, results, failures):
        # Flower supplies the same global aggregate in every result. Averaging it again is unnecessary.
        return results[0][1].parameters, {}


class _WorkflowTransport:
    def __init__(self, grid, requests, initial, config, audit):
        self.grid = grid
        self.requests = {message.metadata.dst_node_id: message for message in requests}
        self.initial, self.config, self.audit = initial, config, audit
        self.training = []
        self.uplink_bytes = self.downlink_bytes = 0

    def send_and_receive(self, messages, timeout=None):
        messages = list(messages)
        stage = messages[0].content[RECORD_KEY_CONFIGS][Key.STAGE]
        if stage == Stage.COLLECT_MASKED_VECTORS:
            # Use named weights and the original per-node config, including list-valued settings.
            for message in messages:
                original = self.requests[message.metadata.dst_node_id]
                message.content = RecordDict({
                    "arrays": self.initial,
                    "config": ConfigRecord(dict(original.content["config"]) | self.config),
                    RECORD_KEY_CONFIGS: message.content[RECORD_KEY_CONFIGS],
                })
        self.downlink_bytes += sum(_record_bytes(record) for message in messages
                                   for record in message.content.values())
        replies = list(self.grid.send_and_receive(messages, timeout=timeout))
        for reply in replies:
            if reply.has_error():
                raise RuntimeError(f"Falló un cliente SecAgg+ ({stage}): {reply.error.reason}")
        if sorted(reply.metadata.src_node_id for reply in replies) != sorted(self.requests):
            raise RuntimeError(f"Panel incompleto o repetido en SecAgg+ ({stage}).")
        self.uplink_bytes += sum(_record_bytes(record) for reply in replies
                                 for record in reply.content.values())
        if stage == Stage.COLLECT_MASKED_VECTORS:
            training = []
            for reply in replies:
                if any(reply.content.array_records.values()):
                    raise RuntimeError("Una respuesta SecAgg+ contiene tensores sin enmascarar.")
                audited = copy(reply)
                audited.content = RecordDict({
                    key: metrics for key, metrics in reply.content.metric_records.items()
                    if key == "metrics" or key.startswith("station-")
                })
                training.append(audited)
            self.training = self.audit(training)
            # Abort before unmasking: an aggregate of one contributor would reveal its update.
            if sum(reply.content["metrics"]["num-examples"] > 0 for reply in self.training) < 2:
                raise ValueError("SecAgg+ requiere al menos dos clientes que entrenen en cada ronda agregada.")
        return replies


def secure_round(grid, number, requests, initial, max_weight, weight_key, audit):
    if len(requests) * _QUANTIZATION_RANGE >= _MODULUS_RANGE:
        raise ValueError("El panel es demasiado grande para el rango de cuantización de SecAgg+.")
    scaled_max_weight = float(max_weight * _WEIGHT_SCALE)
    transport = _WorkflowTransport(grid, requests, initial, {
        "secagg-weight-key": weight_key, "secagg-max-weight": scaled_max_weight,
    }, audit)
    metadata = requests[0].metadata
    clients = [GridClientProxy(node, grid, metadata.run_id) for node in transport.requests]
    context = LegacyContext(Context(
        run_id=metadata.run_id, node_id=metadata.src_node_id, node_config={}, run_config={},
        state=RecordDict({
            MAIN_CONFIGS_RECORD: ConfigRecord({WorkflowKey.CURRENT_ROUND: number}),
            MAIN_PARAMS_RECORD: initial,
        }),
    ), strategy=_WorkflowStrategy())
    for client in clients:
        context.client_manager.register(client)
    workflow = SecAggPlusWorkflow(
        num_shares=0.5, reconstruction_threshold=1.0, max_weight=scaled_max_weight,
        quantization_range=_QUANTIZATION_RANGE, modulus_range=_MODULUS_RANGE, timeout=3600,
    )
    started = perf_counter()
    workflow(transport, context)
    result = context.state[MAIN_PARAMS_RECORD]
    if result is initial:
        raise RuntimeError("Flower no completó la agregación SecAgg+.")

    restored = {}
    for (key, template), array in zip(initial.items(), result.to_numpy_ndarrays(), strict=True):
        array = array.astype(template.dtype, copy=False)
        if array.shape != tuple(template.shape) or not np.isfinite(array).all():
            raise ValueError(f"SecAgg+ devolvió tensores globales inválidos: {key}.")
        restored[key] = Array(array)
    return ArrayRecord(restored), transport.training, MetricRecord({
        "secagg-round-seconds": perf_counter() - started,
        "secagg-uplink-bytes": transport.uplink_bytes,
        "secagg-downlink-bytes": transport.downlink_bytes,
    })
