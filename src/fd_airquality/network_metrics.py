"""Account for the application records exchanged by Flower, by direction."""

import csv
from time import perf_counter

from flwr.app import ArrayRecord, ConfigRecord, MetricRecord

NETWORK_METRICS_FILE = "network_metrics.csv"


def _record_bytes(record):
    if isinstance(record, ArrayRecord):
        return sum(len(key.encode()) + len(value.data) for key, value in record.items())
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


def _traffic(messages, direction):
    classes = {ArrayRecord: "arrays", MetricRecord: "metrics", ConfigRecord: "control"}
    sizes = dict.fromkeys(classes.values(), 0)
    for message in messages:
        if message.has_content():
            for name, record in message.content.items():
                sizes[classes[type(record)]] += len(name.encode()) + _record_bytes(record)
    return {
        f"{direction}-messages": len(messages),
        **{f"{direction}-{key}-bytes": value for key, value in sizes.items()},
    }


class TrafficGrid:
    """Measure each exchange without serializing an additional copy of the tensors."""

    def __init__(self, grid):
        self.grid = grid
        self.exchanges = []

    def get_node_ids(self):
        return self.grid.get_node_ids()

    def send_and_receive(self, messages, *, timeout=None):
        requests = list(messages)
        if not requests:
            return self.grid.send_and_receive(requests, timeout=timeout)
        first = requests[0]
        config = first.content.get("config", {})
        split = "train" if first.metadata.message_type.split(".", 1)[0] == "train" else config.get("split")
        down = _traffic(requests, "downlink")
        started = perf_counter()
        replies = list(self.grid.send_and_receive(requests, timeout=timeout))
        wall = perf_counter() - started
        self.exchanges.append({
            "round": config.get("server-round", first.metadata.group_id), "split": split,
            "exchange-wall-seconds": wall, **down, **_traffic(replies, "uplink"),
        })
        return replies

    def write(self, output):
        if self.exchanges:
            with (output / NETWORK_METRICS_FILE).open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=self.exchanges[0].keys())
                writer.writeheader()
                writer.writerows(self.exchanges)
