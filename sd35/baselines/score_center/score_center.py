"""Score centering for reward-weighted flow matching (weighted-FM form).

Pure tensor functions used by the DiffusionNFT/GuidanceNFT SD3.5 trainer when
``config.score_center.enabled`` is true.  Notation:

    W_i      = exp(clip(A_i) / beta_w), normalised to unit mean over the batch
    m_hat(z) = sum_j rho_j(z) W_j,   rho = posterior over the prompt bank
    loss_i   = a_i/2 ||delta||^2 - c_i <delta, u_i - v_ref>
    delta    = v_theta(z) - v_ref(z)

with (a, c) chosen by the two switches below:

    centering  regularizer   a              c            meaning
    ---------  -----------   ------------   ----------   ---------------------------------
    True       True          W              W - m_hat    centered loss with reference term
    True       False         W - m_hat      W - m_hat    centered loss without trust term
    False      (ignored)     W              W            plain weighted FM (uncentered RWR)

This is ``mode="weighted_fm"``. ``mode="nft"`` applies the centering as an
advantage correction inside DiffusionNFT.
NFT's loss expands to A/2 ||v - u||^2 + (1 - A)/2 ||v - v_ref||^2 with
A = (2r - 1)/beta and mixing weight r = clip(A_raw, +-c)/(2c) + 1/2. Replacing
A by A - m_hat(z) in both coefficients is the same as replacing r by

    r~ = r - sum_j rho_j(z) r_j + 1/2,

so the trainer keeps NFT's own branch losses (x0 space, adaptive MAE
normalisation, KL term) and only swaps r for r~ (not clipped to [0, 1]).
The posterior temperature is T = alpha * D, D = latent dimension.

Sign convention: the SD3 trainer predicts v = noise - x0 and builds
x_t = (1 - t) x0 + t * noise; ``target_velocity = noise - x0``.  The notation above
uses u = X - eps.  Both delta and (u - v_ref) flip sign together, so the loss is
identical; the Gaussian corruption x_t | X ~ N((1-t)X, t^2 I) is the same.

Everything here is CPU-testable; see ``tests/test_score_center.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch

TIME_WEIGHTS = ("none", "t", "t2")


# --------------------------------------------------------------------------
# Batch-level preparation (called once per outer epoch, identical on all ranks)
# --------------------------------------------------------------------------


def build_group_index(prompt_keys: Sequence[str]) -> torch.Tensor:
    """Return a [N, G_max] LongTensor of same-prompt member indices, -1 padded.

    Row i lists every global sample index whose prompt equals prompt_keys[i]
    (including i itself).  Groups are usually of size num_image_per_prompt but
    may be larger if the sampler drew the same prompt twice in one epoch.
    """

    groups: Dict[str, List[int]] = {}
    for index, key in enumerate(prompt_keys):
        groups.setdefault(key, []).append(index)
    g_max = max(len(members) for members in groups.values())
    out = torch.full((len(prompt_keys), g_max), -1, dtype=torch.long)
    for index, key in enumerate(prompt_keys):
        members = groups[key]
        out[index, : len(members)] = torch.tensor(members, dtype=torch.long)
    return out


def exponential_weights(
    advantages: torch.Tensor, *, beta: float, clip: float, normalize: bool = True
) -> torch.Tensor:
    """W = exp(clip(A, -clip, clip) / beta), optionally normalised to mean 1.

    Normalising by a batch-global constant rescales every term of the loss by
    the same factor (equivalent to a learning-rate change) and keeps the
    centering identity E[W - m | z] = 0 intact.
    """

    if beta <= 0:
        raise ValueError("beta must be positive")
    a = advantages.double().clamp(-clip, clip)
    w = torch.exp(a / beta)
    if normalize:
        w = w / w.mean()
    return w.float()


# --------------------------------------------------------------------------
# Posterior over the prompt bank
# --------------------------------------------------------------------------


def posterior_responsibilities(
    xt: torch.Tensor,
    t: torch.Tensor,
    bank: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float = 1.0,
):
    """rho_j(z) ∝ exp(-||x_t - (1-t) X_j||^2 / (2 T t^2)) over valid bank entries.

    Args:
        xt:   [B, ...] noisy inputs.
        t:    [B] noise levels in (0, 1).
        bank: [B, G, ...] candidate clean endpoints for each row's prompt.
        mask: [B, G] bool, True for valid entries.
    Returns:
        rho [B, G] (float64, zero on masked entries) and ESS [B] = 1 / sum rho^2.
    """

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    b, g = mask.shape
    x = xt.reshape(b, 1, -1).float()
    bank_flat = bank.reshape(b, g, -1).float()
    tt = t.reshape(b, 1).double()
    scaled = (1.0 - tt).float().unsqueeze(-1) * bank_flat
    sq = (x - scaled).square().sum(dim=-1).double()  # [B, G]
    logits = -sq / (2.0 * temperature * tt.square())
    logits = logits.masked_fill(~mask, float("-inf"))
    rho = torch.softmax(logits, dim=1)
    rho = torch.where(mask, rho, torch.zeros_like(rho))
    ess = 1.0 / rho.square().sum(dim=1).clamp_min(1e-300)
    return rho, ess


def posterior_mean_weight(rho: torch.Tensor, bank_weights: torch.Tensor) -> torch.Tensor:
    """m_hat = sum_j rho_j W_j (bank_weights [B, G], masked entries arbitrary)."""

    return (rho * bank_weights.double()).sum(dim=1).float()


def temperature_from_alpha(alpha: float, xt: torch.Tensor) -> float:
    """Posterior temperature T = alpha * D, D = number of elements of one sample."""

    if alpha <= 0:
        raise ValueError("alpha must be positive")
    return float(alpha) * float(xt[0].numel())


# --------------------------------------------------------------------------
# NFT mode
# --------------------------------------------------------------------------


def nft_mixing_weight(advantages: torch.Tensor, *, adv_clip_max: float) -> torch.Tensor:
    """NFT's per-sample mixing weight r = clamp(clip(A, +-c) / (2c) + 1/2, 0, 1).

    Same formula as the trainer's ``r``; used for the bank weights r_j.
    """

    a = advantages.float().clamp(-adv_clip_max, adv_clip_max)
    return (a / adv_clip_max / 2.0 + 0.5).clamp(0.0, 1.0)


def centered_nft_mixing_weight(r: torch.Tensor, rho: torch.Tensor, bank_r: torch.Tensor):
    """r~ = r - m_hat_r(z) + 1/2 with m_hat_r = sum_j rho_j r_j; returns (r~, m_hat_r).

    Equivalent to A~ = A - E[A | z] in both NFT coefficients (A = (2r - 1)/beta);
    r~ is deliberately not clipped to [0, 1].
    """

    m_hat = posterior_mean_weight(rho, bank_r)
    return r.float() - m_hat + 0.5, m_hat


# One bin per point of the SD3 (shift 3) 10-step rollout grid; the 5-step grid points also
# fall into distinct bins.
T_BIN_EDGES = (0.0, 0.14, 0.37, 0.53, 0.65, 0.75, 0.82, 0.885, 0.935, 0.98, 1.01)


def centering_diagnostics(a: torch.Tensor, a_centered: torch.Tensor, t: torch.Tensor,
                          ess: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per-noise-level sums for checking how far the centering is a pure time weighting.

    a = 2r - 1 and a_centered = 2r~ - 1 per sample. Offline, per bin k:
        slope g_k = ta / aa                 (least-squares fit a_centered = g a)
        cos2_k    = ta^2 / (aa * tt)        (1: a_centered is exactly g(t) a)
        ESS_k     = ess / n
    Every key is always emitted, so ranks reduce identical key sets.
    """

    a, a_centered, t, ess = a.float(), a_centered.float(), t.float(), ess.float()
    out = {}
    for k in range(len(T_BIN_EDGES) - 1):
        sel = ((t >= T_BIN_EDGES[k]) & (t < T_BIN_EDGES[k + 1])).float()
        out[f"sc_bin{k}_n"] = sel.sum()
        out[f"sc_bin{k}_ess"] = (ess * sel).sum()
        out[f"sc_bin{k}_aa"] = (a * a * sel).sum()
        out[f"sc_bin{k}_ta"] = (a_centered * a * sel).sum()
        out[f"sc_bin{k}_tt"] = (a_centered * a_centered * sel).sum()
    return out


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------


def _time_weight(t: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return torch.ones_like(t, dtype=torch.float32)
    if mode == "t":
        return t.float()
    if mode == "t2":
        return t.float().square()
    raise ValueError(f"time_weight must be one of {TIME_WEIGHTS}, got {mode!r}")


@dataclass
class ScoreCenterOutput:
    per_example: torch.Tensor  # [B] differentiable
    coef_quadratic: torch.Tensor  # a_i, detached
    coef_linear: torch.Tensor  # c_i, detached


def score_center_loss(
    *,
    prediction: torch.Tensor,
    reference: torch.Tensor,
    target_velocity: torch.Tensor,
    weight: torch.Tensor,
    m_hat: torch.Tensor,
    t: torch.Tensor,
    centering: bool = True,
    regularizer: bool = True,
    time_weight: str = "none",
    loss_scale: float = 1.0,
) -> ScoreCenterOutput:
    """Per-example score-centered weighted-FM loss (mean over latent elements).

    Only ``prediction`` carries gradients; everything else is detached here.
    """

    reference = reference.detach().float()
    target_velocity = target_velocity.detach().float()
    weight = weight.detach().float()
    m_hat = m_hat.detach().float()
    delta = prediction.float() - reference
    reduce_dims = tuple(range(1, delta.ndim))
    quad = 0.5 * delta.square().mean(dim=reduce_dims)
    lin = (delta * (target_velocity - reference)).mean(dim=reduce_dims)
    if centering:
        c = weight - m_hat
        a = weight if regularizer else c
    else:
        c = weight
        a = weight
    per_example = (a * quad - c * lin) * _time_weight(t, time_weight) * float(loss_scale)
    return ScoreCenterOutput(per_example=per_example, coef_quadratic=a.detach(), coef_linear=c.detach())


def ess_diagnostics(ess: torch.Tensor, t: torch.Tensor, group_size: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Rank-consistent scalar diagnostics (sums + counts so empty bins are safe).

    Report ratios offline: e.g. sc_ess_t_hi = sc_ess_t_hi_sum / sc_count_t_hi.
    """

    t = t.float()
    ess = ess.float()
    frac = ess / group_size.float().clamp_min(1.0)
    out = {
        "sc_ess_mean": ess.mean(),
        "sc_ess_frac_mean": frac.mean(),
        "sc_ess_collapsed_fraction": (ess < 1.5).float().mean(),
    }
    bins = {"lo": (0.0, 0.5), "mid": (0.5, 0.9), "hi": (0.9, 1.01)}
    for name, (lo, hi) in bins.items():
        sel = ((t >= lo) & (t < hi)).float()
        out[f"sc_ess_t_{name}_sum"] = (ess * sel).sum()
        out[f"sc_count_t_{name}"] = sel.sum()
    return out
