import json

import numpy as np
import pandas as pd
import pytest

from fd_airquality.cli import main
from fd_airquality.mode_plots import plot_modes


@pytest.fixture
def backtest(tmp_path):
    source = tmp_path / "backtest"
    folds, outcomes, rows = [], [], []
    for fold in (1, 2):
        fold_dir = source / f"fold_{fold:03d}" / "comparison"
        fold_dir.mkdir(parents=True)
        folds.append({"fold": fold, "test_start": f"2026-01-0{fold} 00:00:00",
                      "test_end": f"2026-01-0{fold + 1} 00:00:00"})
        # A relocated report should never follow a stored absolute path.
        outcomes.append({"fold": fold, "status": "completed", "comparison": "/previous/worktree/comparison"})
        candidates = []
        for mode, value in (("local", 1.5), ("centralized", 1.), ("federated", 2.), ("federated-gateways", .5)):
            federated = mode.startswith("federated")
            for model, adaptation, seed, rank, strategy in (
                ("mlp", "full", 42, 4, "fedavg"), ("mlp", "full", 43, 4, "fedavg"),
                ("ttm-r3", "lora", 42, 4, "fedavg"), ("ttm-r3", "lora", 42, 8, "fedavg"),
                ("ttm-r3", "zero-shot", 42, None, "none"),
                ("ttm-r3", "flora", 42, 4, "fedavg"),
                ("mlp", "full", 42, 4, "fedprox"),
            ):
                if not federated and (adaptation == "flora" or strategy == "fedprox"):
                    continue
                score = 3. if adaptation == "zero-shot" else value * fold
                candidates.append({
                    "run": f"{model}/{adaptation}/{mode}/{strategy}-{seed}-{rank}",
                    "model": model, "adaptation": adaptation, "mode": mode, "seed": seed, "lora_rank": rank,
                    "strategy": strategy if federated else "none",
                    "selection_metric": "station_validation_macro-mase" if mode == "local" else "validation_macro-mase",
                    "macro-mase": score,
                    "macro-rmsse": 0. if mode == "centralized" else score,
                    "macro-scaled-crps": np.nan if fold == 2 and model == "mlp" else score,
                })
        pd.DataFrame(candidates).to_csv(fold_dir / "comparison.csv", index=False)
        (fold_dir / "comparison.json").write_text(json.dumps({"manifest_sha256": f"panel-{fold}"}))
        rows.extend({"fold": fold, **row} for row in candidates)
    (source / "backtest.json").write_text(json.dumps({
        "stage": "evaluation", "source_sha256": "prepared", "pollutant": "PM25", "folds": folds, "results": outcomes,
    }))
    pd.DataFrame(rows).to_csv(source / "temporal_comparison.csv", index=False)
    return source


def test_plot_modes_regenerates_six_views_and_keeps_variants_separate(backtest, tmp_path):
    output = tmp_path / "plots"
    original = (backtest / "temporal_comparison.csv").read_bytes()
    main(["plot", str(backtest), "--modes", "--output", str(output)])
    metadata = json.loads((output / "plots.json").read_text())
    assert metadata["source_sha256"] == "prepared"
    assert len(metadata["figures"]) == 6
    for figure in metadata["figures"]:
        for extension in ("png", "pdf"):
            assert (output / f"{figure['stem']}.{extension}").stat().st_size > 1000
    assert (output / "comparacion_modos.pdf").is_file()
    page = (output / "index.html").read_text()
    assert page.index("01_modos.png") < page.index("06_modelos_por_modo.png")
    assert (backtest / "temporal_comparison.csv").read_bytes() == original

    scores = pd.read_csv(output / "metricas_por_modo.csv")
    assert scores.loc[scores["model"].eq("mlp"), "macro-scaled-crps"].isna().all()
    assert set(scores.loc[scores["model"].eq("mlp"), "seed"]) == {42, 43}
    pairs = pd.read_csv(output / "diferencias_por_modo.csv")
    central = pairs.loc[pairs["reference"].eq("centralized")]
    assert len(central) == 15
    assert central["macro-rmsse-difference-pct"].isna().all()
    assert set(central.loc[central["model"].eq("ttm-r3"), "lora_rank"]) == {4, 8}
    assert set(central.loc[central["mode"].eq("local"), "macro-mase-difference-pct"]) == {50.}
    gateways = pairs.loc[pairs["reference"].eq("federated")]
    assert set(gateways["macro-mase-difference-pct"]) == {-75.}
    assert set(gateways["federated_strategy"]) == {"fedavg", "fedprox"}
    with pytest.raises(ValueError, match="ya existe"):
        plot_modes(backtest, output)


def test_plot_modes_rejects_rows_from_another_backtest(backtest):
    path = backtest / "temporal_comparison.csv"
    rows = pd.read_csv(path)
    rows.loc[0, "run"] = "run-from-another-backtest"
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="no coincide con la comparación auditada del fold 1"):
        plot_modes(backtest)
    assert not (backtest / "plots_modes").exists()
