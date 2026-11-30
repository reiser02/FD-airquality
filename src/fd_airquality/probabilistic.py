"""Masked quantile scores on the supplied grid, with optional seasonal scaling."""

from __future__ import annotations

import numpy as np
import torch

MEDIAN_ANCHORED_REARRANGEMENT = "sort_tails_clip_at_median_v1"
DECILES = tuple(i / 10 for i in range(1, 10))


def multi_quantile_loss(levels):
    from neuralforecast.losses.pytorch import MQLoss

    loss = MQLoss(quantiles=list(levels))
    # Quantile levels are configuration, not weights to save or aggregate.
    quantiles = loss.quantiles.detach()
    del loss.quantiles
    loss.register_buffer("quantiles", quantiles, persistent=False)
    return loss


def masked_forecast_loss(point, target, mask, *, loss=None, quantiles=None, levels=()):
    """NeuralForecast loss on normalized observed targets, with point MSE for diagnostics."""
    squared = (point[mask] - target[mask]).square()
    if loss is None:
        return squared.mean(), squared.sum()
    objective = loss(y=target.unsqueeze(-1), y_hat=quantiles.unsqueeze(-2), mask=mask.unsqueeze(-1))
    return objective / len(levels), squared.sum()


def rearrange_around_median(quantiles: torch.Tensor, median_index: int) -> torch.Tensor:
    """Order each tail without moving its central forecast or using any labels."""
    median = quantiles[..., median_index:median_index + 1]
    lower = quantiles[..., :median_index].sort(dim=-1).values.minimum(median)
    upper = quantiles[..., median_index + 1:].sort(dim=-1).values.maximum(median)
    return torch.cat((lower, median, upper), dim=-1)


def quantile_statistics(
    actual: np.ndarray, quantiles: np.ndarray, levels, *, raw_quantiles: np.ndarray | None = None,
    seasonal_scale: float = 0., origin_days: np.ndarray | None = None, crps_levels=None,
) -> dict:
    levels = np.asarray(levels, dtype=float)
    if (quantiles.shape != actual.shape + (len(levels),) or len(levels) < 2
            or not np.isfinite(quantiles).all() or not np.isfinite(levels).all()
            or np.any(np.diff(levels) <= 0) or levels[0] <= 0 or levels[-1] >= 1):
        raise ValueError("Cuantiles no finitos, niveles inválidos o forma incompatible.")
    observed = np.isfinite(actual)
    truth, forecasts = actual[observed], quantiles[observed]
    if not len(truth):
        raise ValueError("No hay targets observados para evaluar cuantiles.")
    delta = truth[:, None] - forecasts
    pinball = np.maximum(levels * delta, (levels - 1) * delta)
    # Trapezoidal quadrature over [0,1], with constant quantile tails. Retain
    # crossing diagnostics; do not silently sort or claim exact continuous CRPS.
    if crps_levels is not None:
        # Score identical levels, interpolating in the quantile function when
        # an explicitly selected checkpoint reports a different native grid.
        insertion = np.searchsorted(levels, crps_levels)
        upper = insertion.clip(0, len(levels) - 1)
        lower = (insertion - 1).clip(0, len(levels) - 1)
        width = levels[upper] - levels[lower]
        fraction = np.divide(crps_levels - levels[lower], width, out=np.zeros_like(width), where=width > 0)
        crps_delta = delta[:, lower] + fraction * (delta[:, upper] - delta[:, lower])
    else:
        crps_levels, crps_delta = levels, delta
    grid = np.r_[0., crps_levels, 1.]
    errors = np.column_stack([crps_delta[:, 0], crps_delta, crps_delta[:, -1]])
    integrand = np.maximum(grid * errors, (grid - 1) * errors)
    crps = 2 * np.trapezoid(integrand, grid, axis=1)
    stats = {
        "quantile-loss-sum": float((2 * pinball).sum()),
        "quantile-count": int(pinball.size),
        "quantile-crossings": int((np.diff(forecasts, axis=1) < 0).any(axis=1).sum()),
        "probabilistic-targets": len(truth),
        # Finite-grid approximation of 2 ∫ pinball dτ, not the
        # unnormalized training MQLoss nor exact continuous CRPS.
        "crps-sum": float(crps.sum()),
        "crps-count": len(truth),
        "crps": float(crps.mean()),
    }
    scaled = crps / seasonal_scale if np.isfinite(seasonal_scale) and seasonal_scale > 0 else None
    if scaled is not None:
        stats.update({"scaled-crps": float(scaled.mean()), "scaled-crps-sum": float(scaled.sum()),
                      "scaled-crps-count": len(scaled)})
    if origin_days is not None:
        days = np.broadcast_to(np.asarray(origin_days)[:, None], actual.shape)[observed]
        for day in np.unique(days):
            rows = days == day
            prefix = f"block-{day}"
            stats[f"{prefix}-crps-error-sum"] = float(crps[rows].sum())
            stats[f"{prefix}-crps-target-count"] = int(rows.sum())
            if scaled is not None:
                stats[f"{prefix}-scaled-crps-error-sum"] = float(scaled[rows].sum())
                stats[f"{prefix}-scaled-crps-target-count"] = int(rows.sum())
    if raw_quantiles is not None:
        if raw_quantiles.shape != quantiles.shape or not np.isfinite(raw_quantiles).all():
            raise ValueError("Cuantiles originales no finitos o con forma incompatible.")
        raw = raw_quantiles[observed]
        stats["quantile-raw-crossings"] = int((np.diff(raw, axis=1) < 0).any(axis=1).sum())
    median = np.flatnonzero(np.isclose(levels, .5))
    wis = .5 * np.abs(truth - forecasts[:, median[0]]) if len(median) else None
    intervals = 0
    for index, lower_level in enumerate(levels):
        if lower_level >= .5:
            continue
        upper = np.flatnonzero(np.isclose(levels, 1 - lower_level))
        if not len(upper):
            continue
        lo, hi = forecasts[:, index], forecasts[:, upper[0]]
        alpha = 2 * lower_level
        width = hi - lo
        interval_score = width + 2 / alpha * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))
        if wis is not None:
            wis += alpha / 2 * interval_score
        intervals += 1
        key = f"interval-{round((1 - alpha) * 100):02d}"
        stats.update({f"{key}-covered": int(((truth >= lo) & (truth <= hi)).sum()),
                      f"{key}-width-sum": float(width.sum()), f"{key}-count": len(truth)})
    if wis is not None and intervals:
        stats.update({"wis-sum": float((wis / (intervals + .5)).sum()), "wis-count": len(truth)})
    return stats


def sample_crps(actual: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Exact CRPS of an empirical distribution, on observed labels only.

    E|X-y| - E|X-X'|/2, including diagonal terms (empirical, not fair CRPS).
    """
    if (samples.shape[:-1] != actual.shape or samples.shape[-1] < 1
            or not np.isfinite(samples).all()):
        raise ValueError("Muestras CRPS no finitas o de forma incompatible.")
    observed = np.isfinite(actual)
    if not observed.any():
        raise ValueError("No hay targets observados para CRPS.")
    ordered = np.sort(samples[observed], axis=-1)
    size = ordered.shape[-1]
    weights = 2 * np.arange(1, size + 1) - size - 1
    return np.abs(ordered - actual[observed, None]).mean(axis=-1) - (
        ordered * weights
    ).sum(axis=-1) / size**2
