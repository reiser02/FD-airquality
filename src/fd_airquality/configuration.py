"""TOML defaults with explicit command-line arguments taking precedence."""

from __future__ import annotations

import argparse
import json
import tomllib
from dataclasses import fields
from pathlib import Path

from fd_airquality.settings import RunSettings

DEFAULT_CONFIG = Path("fd-airquality.toml")
RUN_COMMANDS = {"simulate", "baseline", "backtest"}
GATEWAY_COMMANDS = {"simulate", "backtest", "plot-gateways"}
FIXED_PREPARE_DATES = {"train_start", "validation_start", "test_start", "test_end"}
INTERNAL_FOLD_FIELDS = FIXED_PREPARE_DATES | {"validation_hours", "test_hours", "split_mode", "quality_mode"}


def _value(action: argparse.Action, value, location: str):
    multiple = action.nargs in {"+", "*"} or isinstance(action, argparse._AppendAction)
    if multiple:
        if not isinstance(value, list) or not value:
            raise ValueError(f"{location}: se requiere una lista no vacía.")
        values = value
    else:
        values = [value]
    converted = []
    for item in values:
        kind = bool if isinstance(action, (argparse._StoreTrueAction, argparse.BooleanOptionalAction)) else action.type or str
        valid = (isinstance(item, (int, float)) and not isinstance(item, bool) if kind is float
                 else isinstance(item, str) if kind is Path else type(item) is kind)
        if not valid:
            raise ValueError(f"{location}: tipo inválido; se esperaba {kind.__name__}.")
        item = kind(item)
        if action.choices is not None and item not in action.choices:
            raise ValueError(f"{location}: {item!r} no está entre {list(action.choices)}.")
        converted.append(item)
    return converted if multiple else converted[0]


def _load(path: Path, commands: dict[str, argparse.ArgumentParser]) -> dict[str, dict]:
    with path.open("rb") as stream:
        try:
            document = tomllib.load(stream)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"TOML inválido en {path}: {exc}") from exc
    if "benchmark" in document:
        raise ValueError(
            f"{path}: [benchmark] ya no se admite. Traslada sus opciones a [backtest]; "
            "para un solo corte usa folds = 1 en [prepare-backtest]."
        )
    if "prepare" in document:
        raise ValueError(f"{path}: [prepare] ya no se admite. Traslada el preprocesamiento a [prepare-backtest] "
                         "y usa folds = 1 para un único corte automático.")
    unknown = document.keys() - (commands.keys() | {"run", "missing", "availability", "gateways"})
    if unknown:
        raise ValueError(f"Secciones desconocidas en {path}: {sorted(unknown)}")
    sections = {}
    for section, options in document.items():
        if not isinstance(options, dict):
            raise TypeError(f"{path}: [{section}] debe ser una tabla TOML.")
        if section == "missing":
            from fd_airquality.missing import DEFAULT_POLICIES, POLICIES

            if set(options) - DEFAULT_POLICIES.keys() or any(not isinstance(value, str) or value not in POLICIES for value in options.values()):
                raise ValueError(f"{path}: [missing] debe asociar modelos conocidos a políticas válidas.")
            sections[section] = options
            continue
        if section == "availability":
            from fd_airquality.availability import parse_threshold
            from fd_airquality.models import MODEL_NAMES

            if set(options) - set(MODEL_NAMES):
                raise ValueError(f"{path}: [availability] contiene modelos desconocidos.")
            for value in options.values():
                parse_threshold(value)
            sections[section] = options
            continue
        if section == "gateways":
            keys = {"num-clients": "gateway_num_clients", "seed": "gateway_seed"}
            if unknown := options.keys() - keys.keys():
                raise ValueError(f"Opciones desconocidas en {path}: [gateways] {sorted(unknown)}.")
            actions = {action.dest: action for action in commands["plot-gateways"]._actions}
            sections[section] = {
                keys[key]: _value(actions[keys[key]], value, f"{path}: [gateways].{key}")
                for key, value in options.items()
            }
            continue
        command = commands["simulate" if section == "run" else section]
        actions = {action.dest: action for action in command._actions if action.dest not in {"help", "config"}}
        if section == "run":
            actions = {key: value for key, value in actions.items() if key in {field.name for field in fields(RunSettings)}}
        converted = {}
        for key, value in options.items():
            name = key.replace("-", "_")
            if section == "prepare-backtest" and name in (
                FIXED_PREPARE_DATES | {"step_hours", "fold_gap_hours"}
            ):
                raise ValueError(
                    f"{path}: [{section}].{key} ya no se admite. Retira esa opción: "
                    "el calendario se calcula a partir de los datos observados."
                )
            if name not in actions:
                raise ValueError(f"Opción desconocida en {path}: [{section}].{key}")
            if name in converted:
                raise ValueError(f"Opción duplicada en {path}: [{section}].{key}")
            if name == "training_data_availability_threshold" and not isinstance(value, str):
                from fd_airquality.availability import parse_threshold

                parse_threshold(value)
                value = json.dumps(value)
            if name == "epoch_control_metric" and isinstance(value, dict):
                value = json.dumps(value, sort_keys=True)
            converted[name] = _value(actions[name], value, f"{path}: [{section}].{key}")
        sections[section] = converted
    return sections


def parse_configured_args(parser: argparse.ArgumentParser, commands: dict[str, argparse.ArgumentParser],
                          argv: list[str] | None) -> argparse.Namespace:
    defaults = vars(parser.parse_args(argv))
    explicit_path = defaults.get("config")
    path = Path(explicit_path).expanduser() if explicit_path is not None else DEFAULT_CONFIG
    if not path.is_file():
        if explicit_path is not None:
            raise FileNotFoundError(f"No existe el archivo de configuración: {path}")
        return argparse.Namespace(**defaults)
    try:
        sections = _load(path, commands)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    command = defaults["command"]
    configured = (
        (sections.get("run", {}) if command in RUN_COMMANDS else {})
        | (sections.get("gateways", {}) if command in GATEWAY_COMMANDS else {})
        | sections.get(command, {})
    )
    if command in RUN_COMMANDS and "missing" in sections:
        configured.setdefault("missing_policies", json.dumps(sections["missing"], sort_keys=True))
    if command in RUN_COMMANDS and "availability" in sections:
        configured.setdefault("training_availability", json.dumps(sections["availability"], sort_keys=True))
    actions = [action for owner in (parser, *commands.values()) for action in owner._actions]
    saved = [action.default for action in actions]
    try:
        for action in actions:
            action.default = argparse.SUPPRESS
        explicit = vars(parser.parse_args(argv))
    finally:
        for action, default in zip(actions, saved, strict=True):
            action.default = default
    return argparse.Namespace(**(defaults | configured | explicit | {"config": path.resolve()}))
