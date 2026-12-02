"""Compare training modes using the audited test results of one backtest."""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import CenteredNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from fd_airquality.artifacts import file_digest
from fd_airquality.plotting import ADAPTATIONS, IDENTITY_COLUMNS, METRICS, MODELS, UNSCALED_METRICS
from fd_airquality.settings import FEDERATED_MODES, ZERO_SHOT

MODES = {
    "local": ("Local", "#944785", "D"),
    "centralized": ("Centralizado", "#164470", "o"),
    "federated": ("Federado por estación", "#B75316", "s"),
    "federated-gateways": ("Federado por gateways", "#087F73", "^"),
}
SHORT_NAMES = dict(zip(MODES, ("Local", "Centralizado", "Estación", "Gateways"), strict=True))
SCORES = METRICS | {"macro-scaled-crps": "CRPS escalado macro"} | UNSCALED_METRICS
MATCH_COLUMNS = ("lora_rank", "revision", "flowstate_scale_factor", "missing_policy", "selection_metric")
ZERO_SHOT_MATCH = ("model", "revision", "flowstate_scale_factor", "missing_policy")
NO_TRAINING = ("none", ZERO_SHOT)
NOTE = "Test · Igual peso por fold · Menor error es mejor · Comparación descriptiva"


def _load_backtest(source: Path) -> tuple[pd.DataFrame, dict]:
    metadata = json.loads((source / "backtest.json").read_text(encoding="utf-8"))
    stage = metadata.get("stage")
    if stage not in {"evaluation", "development", "final", "all"} or not metadata.get("source_sha256"):
        raise ValueError("Se necesita un backtest con etapa e identidad de la preparación.")
    folds = [entry["fold"] for entry in metadata["folds"]]
    if stage in {"development", "final"}:
        folds = [fold for fold in folds if (fold == metadata["final_holdout_fold"]) == (stage == "final")]
    results = metadata["results"]
    completed = [item["fold"] for item in results if item["status"] == "completed"]
    if not folds or completed != folds or len(results) != len(folds):
        raise ValueError("El backtest no tiene completos todos los folds de la etapa.")

    csv = source / "temporal_comparison.csv"
    rows = pd.read_csv(csv)
    if missing := {*IDENTITY_COLUMNS, "fold"} - set(rows):
        raise ValueError(f"Faltan columnas en temporal_comparison.csv: {sorted(missing)}")
    if set(rows["fold"]) != set(folds) or not rows["mode"].isin(MODES).all():
        raise ValueError("Los folds o modos de temporal_comparison.csv no coinciden con el backtest.")
    metrics = [metric for metric in SCORES if metric in rows]
    match = [key for key in MATCH_COLUMNS if key in rows]
    columns = [*IDENTITY_COLUMNS, *match, *metrics]
    if rows.duplicated(["fold", "run"]).any():
        raise ValueError("El backtest contiene ejecuciones duplicadas dentro de un fold.")

    # Read each audit relative to the backtest, so copied reports do not follow
    # stale absolute paths into another experiment or machine.
    audits = []
    for fold in folds:
        fold_dir = source / f"fold_{fold:03d}"
        comparison = fold_dir / "comparison"
        audit = json.loads((comparison / "comparison.json").read_text(encoding="utf-8"))
        if not audit.get("manifest_sha256"):
            raise ValueError(f"Falta la identidad del panel de test del fold {fold}.")
        manifest = fold_dir / "runtime_manifest.json"
        if not manifest.is_file():
            manifest = source / f"fold_{fold:03d}_manifest.json"
        if manifest.is_file() and file_digest(manifest) != audit["manifest_sha256"]:
            raise ValueError(f"El manifest no coincide con la comparación auditada del fold {fold}.")
        original = pd.read_csv(comparison / "comparison.csv").reindex(columns=columns)
        consolidated = rows.loc[rows["fold"].eq(fold), columns]
        try:
            pd.testing.assert_frame_equal(
                consolidated.sort_values("run").reset_index(drop=True),
                original.sort_values("run").reset_index(drop=True),
                check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12,
            )
        except AssertionError as error:
            raise ValueError(f"El consolidado no coincide con la comparación auditada del fold {fold}.") from error
        audits.append({key: audit[key] for key in ("manifest_sha256", "evaluation_sha256", "warnings")
                       if key in audit} | {"fold": fold})

    rows = rows[["fold", *columns]].copy()
    rows[metrics] = rows[metrics].apply(pd.to_numeric)
    if (rows[metrics].lt(0) | np.isinf(rows[metrics])).any().any():
        raise ValueError("Hay métricas negativas o infinitas en el backtest.")
    if not rows[metrics].notna().any().any():
        raise ValueError("No hay métricas macro de test definidas.")
    if "lora_rank" in rows:
        rows.loc[rows["adaptation"].isin(("full", *NO_TRAINING)), "lora_rank"] = np.nan
    rows.loc[~rows["mode"].isin(FEDERATED_MODES), "strategy"] = "none"
    keys = rows[["model", "adaptation", "seed", *match]].copy()
    if "selection_metric" in keys:
        # Local chooses one checkpoint per station; the criterion is still the
        # same macro metric used by the other modes.
        keys["selection_metric"] = keys["selection_metric"].astype("string").str.replace(
            r"^station_validation_", "validation_", regex=True,
        )
    rows["case"] = keys.groupby(list(keys), dropna=False, sort=False).ngroup()
    if rows.duplicated(["fold", "case", "mode", "strategy"]).any():
        raise ValueError("Hay configuraciones ambiguas dentro de un fold; no se elige una por su error.")
    provenance = {
        "source": str(source), "stage": stage, "pollutant": metadata["pollutant"],
        "source_sha256": metadata["source_sha256"], "temporal_comparison_sha256": file_digest(csv),
        "audits": audits, "test_periods": [
            item for item in metadata["folds"] if item["fold"] in folds
        ],
    }
    return rows, provenance


def _summarize(rows: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    identity = ["case", "mode", "strategy"]
    columns = ["model", "adaptation", "seed", *(key for key in MATCH_COLUMNS if key in rows)]
    grouped = rows.groupby(identity, sort=False)
    means = grouped[metrics].mean().where(grouped[metrics].count().eq(rows["fold"].nunique()))
    result = grouped[columns].first().join(grouped["fold"].size().rename("num-folds")).join(means).reset_index()
    result["label"] = [
        MODELS.get(model, model) + (f" · {ADAPTATIONS.get(adaptation, adaptation)}"
                                   if adaptation not in {"full", "none"} else "")
        for model, adaptation in zip(result["model"], result["adaptation"], strict=True)
    ]
    variant = result.groupby("label")["case"].transform("nunique").gt(1)
    result.loc[variant, "label"] += " · s" + result.loc[variant, "seed"].astype(str)
    if "lora_rank" in result:
        ranked = variant & result["lora_rank"].notna()
        ranks = result.loc[ranked, "lora_rank"].map(" · r{:g}".format).astype(str)
        result.loc[ranked, "label"] += ranks
    ambiguous = result.groupby("label")["case"].transform("nunique").gt(1)
    result.loc[ambiguous, "label"] += " · #" + result.loc[ambiguous, "case"].add(1).astype(str)
    return result


def _matched(summary: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    trained = summary.loc[~summary["adaptation"].isin(NO_TRAINING) & summary["mode"].isin(modes)]
    federated = trained["mode"].isin(FEDERATED_MODES)
    strategies = sorted(trained.loc[federated, "strategy"].unique()) if federated.any() else ["none"]
    blocks = []
    for strategy in strategies:
        block = trained.loc[~federated | trained["strategy"].eq(strategy)]
        block = block.loc[block.groupby("case")["mode"].transform("nunique").eq(len(modes))]
        blocks.append(block.assign(federated_strategy=strategy))
    result = pd.concat(blocks)
    if len(strategies) > 1:
        result["label"] += " · " + result["federated_strategy"]
    return result.sort_values(["label", "case"])


def _differences(rows: pd.DataFrame, pairs: pd.DataFrame, reference: str, metrics: list[str]) -> pd.DataFrame:
    fold = ["fold"] if "fold" in rows else []
    keys = ["case", "federated_strategy", *fold]
    columns = ["case", "mode", "strategy", "federated_strategy", "label", "model", "adaptation", "seed"]
    if "lora_rank" in pairs:
        columns.append("lora_rank")
    observations = pairs[columns].merge(
        rows[["case", "mode", "strategy", *fold, *metrics]], on=["case", "mode", "strategy"],
    )
    baseline = observations.loc[observations["mode"].eq(reference), keys + metrics]
    result = observations.loc[observations["mode"].ne(reference)].merge(
        baseline, on=keys, suffixes=("", "-ref"), validate="many_to_one",
    ).assign(reference=reference)
    for metric in metrics:
        result[f"{metric}-difference-pct"] = 100 * (result[metric] / result[f"{metric}-ref"].where(
            result[f"{metric}-ref"].gt(0),
        ) - 1)
    return result


def _figure(title, *, height=5.5, width=13, note=NOTE):
    figure = Figure(figsize=(width, height), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    figure.suptitle(title, fontsize=18, fontweight="bold")
    figure.supxlabel(note, color="#475569", fontsize=9)
    return figure


def _style(axis):
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=5, labelsize=9)


def _rows(axis, labels):
    _style(axis)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_ylim(len(labels) - .5, -.5)


def _heatmap(axis, values, tick_labels, *, norm=None):
    matrix = values.to_numpy()
    finite = np.isfinite(matrix)
    difference = norm is not None
    cmap = colormaps["BrBG_r" if difference else "Blues_r"].with_extremes(bad="#edf2f7")
    image = axis.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm, aspect="auto")
    minima = values.min(axis=1).to_numpy()
    for (row, column), value in np.ndenumerate(matrix):
        red, green, blue, _ = cmap(image.norm(value)) if finite[row, column] else (1, 1, 1, 1)
        text = (f"{value:+.1f} %" if difference else f"{value:.4f}") if finite[row, column] else "N/D"
        axis.text(column, row, text.replace(".", ","), ha="center", va="center", fontsize=9,
                  color="white" if .213 * red + .715 * green + .072 * blue < .5 else "#14273a",
                  fontweight="bold" if not difference and value == minima[row] else "normal")
    _rows(axis, values.index)
    axis.set_xticks(range(len(tick_labels)), tick_labels)
    axis.xaxis.tick_top()
    axis.set_xticks(np.arange(len(tick_labels)) - .5, minor=True)
    axis.set_yticks(np.arange(len(values)) - .5, minor=True)
    axis.grid(which="minor", color="white", linewidth=.7)
    axis.tick_params(which="minor", length=0)
    return image


def _absolute(rows, modes, metrics):
    title = "Los cuatro modos, modelo por modelo" if len(modes) == 4 else "Comparación de modos, modelo por modelo"
    figure = _figure(title, height=max(5.5, rows["label"].nunique() * .36 + 2.2),
                     width=max(9, len(metrics) * 4 + 2),
                     note=f"{NOTE}\nNegrita: menor error para el mismo modelo y adaptación.")
    axes = figure.subplots(ncols=len(metrics), squeeze=False, sharey=True).flat
    for axis, metric in zip(axes, metrics, strict=True):
        values = rows.pivot(index="label", columns="mode", values=metric).reindex(columns=modes)
        _heatmap(axis, values, [SHORT_NAMES[mode] for mode in modes])
        axis.set_title(SCORES[metric], loc="left", fontweight="bold")
    return figure


def _relative(data, modes, metrics, reference, fold_data=None):
    gateways = reference == "federated"
    title = ("Gateways frente a federación por estación" if gateways
             else "Diferencia frente al modo centralizado")
    note = "100 × (error del modo / error de referencia − 1). Negativo: menor error en el modo comparado."
    if gateways:
        note += f"\nEn {SCORES[metrics[0]]}, se indican los folds con menor error / folds comparables."
    figure = _figure(title, height=max(5.5, data["label"].nunique() * .41 + 2.4),
                     width=max(9, len(metrics) * 4 + 2), note=note)
    axes = figure.subplots(ncols=len(metrics), squeeze=False, sharey=True).flat
    for axis, metric in zip(axes, metrics, strict=True):
        delta = f"{metric}-difference-pct"
        values = data.pivot(index="label", columns="mode", values=delta).reindex(columns=modes)
        positions = np.arange(len(values))
        offsets = np.linspace(-.24, .24, len(modes)) if len(modes) > 1 else [0]
        for mode, offset in zip(modes, offsets, strict=True):
            name, color, marker = MODES[mode]
            changes = values[mode]
            if gateways:
                axis.barh(positions, changes, height=.65, color=np.where(changes.lt(0), "#087f73", "#b75316"))
            else:
                valid = changes.notna()
                y = positions[valid] + offset
                axis.hlines(y, 0, changes[valid], color=color, alpha=.3, linewidth=1.5)
                axis.scatter(changes[valid], y, color=color, marker=marker, s=35, label=name, zorder=3)
            for position in positions[changes.isna()]:
                axis.annotate("N/D", (0, position + offset), xytext=(3, 0), textcoords="offset points",
                              va="center", color="#64748b", fontsize=8)
        if gateways and metric == metrics[0]:
            support = (fold_data.groupby("label")[delta].agg(wins=lambda values: values.lt(0).sum(), folds="count")
                       .reindex(values.index, fill_value=0))
            for position, (change, (wins, folds)) in enumerate(zip(changes, support.to_numpy(), strict=True)):
                if pd.notna(change) and folds:
                    axis.annotate(f"{wins}/{folds}", (max(0, change), position), xytext=(4, 0),
                                  textcoords="offset points", va="center", fontsize=8)
        axis.set_title(SCORES[metric], fontweight="bold", loc="left")
        axis.axvline(0, color="#64748b", linewidth=1)
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=.22)
        axis.margins(x=.18)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        _rows(axis, values.index)
    if not gateways:
        figure.axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncols=len(modes),
                              frameon=False, fontsize=9)
    return figure


def _by_fold(data, modes, metric):
    delta = f"{metric}-difference-pct"
    finite = data[delta].dropna()
    norm = CenteredNorm(halfrange=max(.01, finite.abs().max()) if not finite.empty else 1)
    figure = _figure(f"Diferencia de {SCORES[metric]} por fold",
                     height=max(5.5, data["label"].nunique() * .36 + 2.5), width=max(9, len(modes) * 4 + 2),
                     note="Referencia: centralizado del mismo fold. Negativo: menor error en el modo comparado.")
    axes = figure.subplots(ncols=len(modes), squeeze=False, sharey=True).flat
    for axis, mode in zip(axes, modes, strict=True):
        values = data.loc[data["mode"].eq(mode)].pivot(index="label", columns="fold", values=delta)
        image = _heatmap(axis, values, [f"F{fold}" for fold in values], norm=norm)
        axis.set_title(MODES[mode][0], loc="left", color=MODES[mode][1], fontweight="bold")
    figure.colorbar(image, ax=figure.axes, shrink=.82, format=PercentFormatter(xmax=100))
    return figure


def _zero_shot(summary, details, metric):
    keys = [key for key in ZERO_SHOT_MATCH if key in summary]
    reference = details.loc[details["adaptation"].eq(ZERO_SHOT)]
    # A zero-shot candidate is evaluated once per mode, not once per training
    # seed. Collapse the modes only if their scores coincide in every fold.
    grouped = reference.groupby([*keys, "fold"], dropna=False)[metric]
    same = grouped.first().where(grouped.count().eq(grouped.size()) & grouped.nunique().eq(1))
    complete = same.groupby(level=keys, dropna=False)
    scores = complete.mean().where(complete.count().eq(details["fold"].nunique())).dropna()
    trained = summary.loc[~summary["adaptation"].isin(NO_TRAINING)]
    return trained.merge(scores.rename("zero-shot"), on=keys, validate="many_to_one")


def _candidate_label(rows):
    label = rows["label"].copy()
    federated = rows["mode"].isin(FEDERATED_MODES)
    label.loc[federated] += " · " + rows.loc[federated, "strategy"]
    return label


def _granite(rows, metric):
    panels = list(rows.groupby(["model", "zero-shot"], sort=False))
    length = max(panel["label"].nunique() for _, panel in panels)
    figure = _figure(f"Granite frente a zero-shot · {SCORES[metric]}",
                     height=max(5, length * .53 + 2.4), width=max(9, len(panels) * 6),
                     note=f"{NOTE}\nLa línea discontinua muestra una referencia idéntica en los modos evaluados.")
    axes = figure.subplots(ncols=len(panels), squeeze=False).flat
    for axis, ((model, baseline), panel) in zip(axes, panels, strict=True):
        panel = panel.assign(label=panel["label"].str.replace(f"{MODELS.get(model, model)} · ", "", regex=False))
        if panel.loc[panel["mode"].isin(FEDERATED_MODES), "strategy"].nunique() > 1:
            panel["label"] = _candidate_label(panel)
        values = panel.pivot(index="label", columns="mode", values=metric)
        axis.axvline(baseline, linestyle="--", color="#64748b", linewidth=1.3)
        axis.set_title(f"{MODELS.get(model, model)} · Zero-shot: {baseline:.4f}".replace(".", ","),
                       loc="left", fontweight="bold")
        for offset, (mode, (_, color, marker)) in zip(np.linspace(-.28, .28, 4), MODES.items(), strict=True):
            if mode in values:
                axis.scatter(values[mode], np.arange(len(values)) + offset, color=color, marker=marker, s=39)
        _rows(axis, values.index)
        axis.grid(axis="x", alpha=.22)
    legend = [Line2D([], [], linestyle="none", marker=marker, color=color, label=name)
              for name, color, marker in MODES.values()]
    figure.axes[0].legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1.1),
                          ncols=2, frameon=False, fontsize=9)
    return figure


def _rankings(rows, modes, metric):
    largest = rows.groupby("mode").size().max()
    figure = _figure(f"Comparación entre modelos dentro de cada modo · {SCORES[metric]}",
                     height=max(5, ((len(modes) + 1) // 2) * (largest * .29 + 1.6)),
                     note=f"{NOTE}\nLas variantes se muestran por separado. Zero-shot se presenta como referencia aparte.")
    axes = figure.subplots(nrows=(len(modes) + 1) // 2, ncols=min(2, len(modes)), sharex=True, squeeze=False)
    for axis, mode in zip(axes.flat, modes, strict=False):
        name, color, marker = MODES[mode]
        scores = rows.loc[rows["mode"].eq(mode)].sort_values(metric)
        labels = _candidate_label(scores)
        positions = np.arange(len(scores))
        axis.scatter(scores[metric], positions, color=color, marker=marker, s=28)
        for position, value in zip(positions, scores[metric], strict=True):
            axis.annotate(f"{value:.4f}".replace(".", ","), (value, position), xytext=(6, 0),
                          textcoords="offset points", va="center", fontsize=8)
        axis.set_title(name, loc="left", fontweight="bold", color=color)
        _rows(axis, labels)
        axis.margins(x=.14)
        axis.grid(axis="x", alpha=.22)
        axis.tick_params(labelbottom=True)
    for unused in list(axes.flat)[len(modes):]:
        unused.set_visible(False)
    return figure


def _write_index(output, provenance, figures):
    sections = "".join(
        f'<section><h2>{html.escape(title)}</h2><p><a href="{stem}.pdf">PDF</a> · '
        f'<a href="{stem}.png">PNG</a></p><img src="{stem}.png" alt="{html.escape(title)}" loading="lazy"></section>'
        for stem, title in figures
    )
    files = ("metricas_por_modo.csv", "metricas_por_fold.csv", "diferencias_por_modo.csv", "diferencias_por_fold.csv")
    tables = " · ".join(f'<a href="{name}">{name}</a>' for name in files if (output / name).is_file())
    context = f"{provenance['pollutant']} · {Path(provenance['source']).name} · etapa {provenance['stage']}"
    periods = " · ".join(
        f"F{item['fold']}: [{item['test_start']}, {item['test_end']})" for item in provenance["test_periods"]
    )
    page = (
        '<!doctype html><html lang="es"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1"><title>Comparación de modos</title>'
        '<style>body{font:16px/1.5 system-ui;max-width:1450px;margin:36px auto;padding:0 24px;'
        'color:#14273a;background:#f2f6f9}section{background:white;padding:22px;margin:20px 0;'
        'border:1px solid #dce6ed;border-radius:12px}img{display:block;width:100%;height:auto}</style>'
        f'<h1>Comparación de modos y modelos</h1><p>{html.escape(context)}</p><p>{NOTE}.</p>'
        f'<p>Periodos de test (UTC): {html.escape(periods)}</p>'
        '<p>Se emparejan variantes compatibles dentro de cada fold. '
        'Una métrica sin soporte en todos los folds queda como N/D en el promedio; '
        'los porcentajes tampoco se definen cuando el error de referencia es cero.</p>'
        '<p><a href="comparacion_modos.pdf">Todas las gráficas en PDF</a> · '
        f'<a href="plots.json">Procedencia y avisos</a></p><p>{tables}</p>{sections}</html>'
    )
    (output / "index.html").write_text(page, encoding="utf-8")


def plot_modes(source: Path, output: Path | None = None) -> Path:
    """Write a gallery, PDF and comparison tables without training or using MLflow."""
    source = source.expanduser().resolve()
    output = (output or source / "plots_modes").expanduser().resolve()
    if output.exists():
        raise ValueError(f"La salida ya existe; indica otra ruta con --output: {output}")
    rows, provenance = _load_backtest(source)
    metrics = [key for key in SCORES if key in rows and rows[key].notna().any()]
    summary = _summarize(rows, metrics)
    # Reproduce the original three scaled metrics; historical backtests may not
    # contain absolute metrics. Use them if scaled scores are unavailable.
    plotted = [key for key in (*METRICS, "macro-scaled-crps") if key in metrics] or metrics
    ranking_metric = next((key for key in [*plotted, *metrics] if summary[key].notna().any()), plotted[0])
    modes = [mode for mode in MODES if summary["mode"].eq(mode).any()]
    figures, changes, fold_changes = [], [], []

    if len(modes) > 1 and not (common := _matched(summary, modes)).empty:
        figures.append(("01_modos", "Comparación de modos", _absolute, (common, modes, plotted)))
        if "centralized" in modes:
            others = [mode for mode in modes if mode != "centralized"]
            overall = _differences(summary, common, "centralized", metrics)
            by_fold = _differences(rows, common, "centralized", metrics)
            changes.append(overall)
            fold_changes.append(by_fold)
            figures.extend([
                ("02_frente_a_centralizado", "Diferencia frente al centralizado",
                 _relative, (overall, others, plotted, "centralized")),
                ("03_por_fold", "Diferencia por fold", _by_fold, (by_fold, others, ranking_metric)),
            ])

    if set(FEDERATED_MODES) <= set(modes) and not (federation := _matched(summary, list(FEDERATED_MODES))).empty:
        reference, gateways = FEDERATED_MODES
        overall = _differences(summary, federation, reference, metrics)
        by_fold = _differences(rows, federation, reference, metrics)
        changes.append(overall)
        fold_changes.append(by_fold)
        figures.append(("04_gateways_vs_estaciones", "Gateways frente a federación por estación",
                        _relative, (overall, [gateways], plotted, reference, by_fold)))

    granite = _zero_shot(summary, rows, ranking_metric)
    if granite[ranking_metric].notna().any():
        figures.append(("05_granite", "Granite frente a zero-shot", _granite, (granite, ranking_metric)))
    ranked = summary.loc[summary["adaptation"].ne(ZERO_SHOT) & summary[ranking_metric].notna()]
    if not ranked.empty:
        ranked_modes = [mode for mode in modes if ranked["mode"].eq(mode).any()]
        figures.append(("06_modelos_por_modo", "Comparación entre modelos dentro de cada modo",
                        _rankings, (ranked, ranked_modes, ranking_metric)))
    if not figures:
        raise ValueError("No hay resultados entrenados o controles con métricas de test comparables.")

    output.mkdir(parents=True, exist_ok=False)
    summary.to_csv(output / "metricas_por_modo.csv", index=False)
    rows.to_csv(output / "metricas_por_fold.csv", index=False)
    if changes:
        pd.concat(changes, ignore_index=True).to_csv(output / "diferencias_por_modo.csv", index=False)
        pd.concat(fold_changes, ignore_index=True).to_csv(output / "diferencias_por_fold.csv", index=False)
    with rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}), PdfPages(output / "comparacion_modos.pdf") as pdf:
        for stem, _, render, arguments in figures:
            figure = render(*arguments)
            figure.savefig(output / f"{stem}.png", dpi=155)
            figure.savefig(output / f"{stem}.pdf")
            pdf.savefig(figure)
            figure.clear()
    catalog = [(stem, title) for stem, title, _, _ in figures]
    provenance.update(metrics={key: SCORES[key] for key in metrics}, ranking_metric=ranking_metric,
                      figures=[{"stem": stem, "title": title} for stem, title in catalog])
    (output / "plots.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_index(output, provenance, catalog)
    return output
