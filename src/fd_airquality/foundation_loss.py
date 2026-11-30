"""IBM forecasting objectives on the observed targets of a downstream window."""

import math

import torch
from torch.nn import functional as F

from fd_airquality.missing import impute_context


def ttm_decomposed_loss(backbone, output, past, past_mask, target, mask):
    from tsfm_public.models.tinytimemixer.modeling_tinytimemixer import MultiPinballLoss

    past_scaled, loc, scale = backbone.scaler(past, past_mask)
    target = backbone.scaler.transform(target.unsqueeze(-1), loc, scale)
    horizon = target.shape[1]
    # The teacher requires a dense signal. Fill gaps only for decomposition;
    # the forecast terms below supervise observed targets only.
    with torch.no_grad():
        past_length = past.shape[1]
        series = torch.cat((
            past_scaled.masked_fill(~past_mask, torch.nan),
            target.masked_fill(~mask.unsqueeze(-1), torch.nan),
        ), dim=1)
        teacher_input = impute_context(series.squeeze(-1), "ffill").unsqueeze(-1)
        trend_target, residual_target = backbone._build_targets(
            teacher_input[:, :past_length], teacher_input[:, past_length:],
        )

    pinball = MultiPinballLoss(backbone.config, reduction="none")
    terms = (
        (output.prediction_outputs, output.quantile_outputs, target, backbone.joint_loss_weight),
        (output.trend_prediction_outputs, output.trend_quantile_outputs, trend_target, backbone.trend_loss_weight),
        (output.residual_prediction_outputs, output.residual_quantile_outputs, residual_target, backbone.residual_loss_weight),
    )
    loss = target.new_zeros(())
    for point, quantiles, labels, weight in terms:
        point = backbone.scaler.transform(point[:, :horizon], loc, scale)
        quantiles = backbone.scaler.transform(quantiles[:, :, :horizon], loc.unsqueeze(1), scale.unsqueeze(1))
        quantile_error = pinball(quantiles, labels).mean(dim=1).squeeze(-1)
        point_error = (point - labels).abs().squeeze(-1)
        loss = loss + weight * (quantile_error + backbone.config.point_extra_weight * point_error)[mask].mean()
    trend = backbone.scaler.transform(output.trend_prediction_outputs[:, :horizon], loc, scale)
    consecutive = mask[:, :-1] & mask[:, 1:]
    change_error = (trend.diff(dim=1) - trend_target.diff(dim=1)).abs().squeeze(-1)
    # Keep the complete-window objective and weight the auxiliary differences
    # by observed support, so splitting a batch cannot change the objective.
    if horizon > 1:
        difference_scale = horizon / (horizon - 1)
        loss = loss + 0.1 * backbone.trend_loss_weight * difference_scale * change_error[consecutive].sum() / mask.sum()
    return loss


def patchtst_reconstruction_loss(backbone, past, target, mask):
    config = backbone.config
    horizon = target.shape[1]
    if horizon >= config.context_length:
        raise ValueError("PatchTST necesita contexto y horizonte dentro de su ventana de reconstrucción.")
    past = past[:, -(config.context_length - horizon):]
    series = torch.cat((past, target), dim=1)
    length = series.shape[1]
    padding = config.context_length - length
    future = torch.zeros_like(series, dtype=torch.bool)
    future[:, -horizon:] = True
    missing = torch.cat((~torch.isfinite(past), ~mask), dim=1)
    output = backbone(
        inputs=F.pad(series.nan_to_num(), (padding, 0)),
        pred_mask=F.pad(future, (padding, 0)),
        miss_mask=F.pad(missing, (padding, 0)),
        pad_mask=F.pad(torch.zeros_like(future), (padding, 0), value=True),
        context_length=length,
        return_loss=True,
    )
    quantiles = output.quantile_outputs
    levels = quantiles.new_tensor(backbone.quantile_levels)
    errors = output.normed_target.unsqueeze(-1) - quantiles
    pinball = 2 * torch.maximum(levels * errors, (levels - 1) * errors)
    weights = output.loss_mask
    if config.patch_loss_windowing is not None:
        weights = (weights.reshape(-1, config.n_patch, config.d_patch) * backbone.patch_loss_window).flatten(1)
    by_window = (pinball.sum(-1) * weights).sum(-1) / weights.sum(-1).clamp_min(1)
    support = mask.sum(dim=1)
    return (by_window * support).sum() / (support.sum() * math.sqrt(config.num_quantile))
