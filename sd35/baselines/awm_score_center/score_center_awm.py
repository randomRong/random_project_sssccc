"""Score centering for AWM (local addition, inactive unless AWM_SC=1).

For each training row z = (x_t, t, c), the bank is the final clean latents X_j of
all rollouts of the same prompt in this epoch (self included). With

    rho_j(z) = softmax_j( -||x_t - (1-t) X_j||^2 / (2 T t^2) ),   T = alpha * D,

the advantage used in the policy loss becomes A_i - sg(m_hat(z)):

  AWM_SC_MODE=plain   m_hat = sum_j rho_j A_j                       (option c)
  AWM_SC_MODE=ghuber  m_hat = sum_j rho_j A_j g_j / sum_j rho_j g_j  (option a)

where g_j is the per-sample weight the AWM matching loss puts on grad mse_j:
for weighting='ghuber', g_j = mse_j^(p-1) with mse_j = mean((v - u_j)^2) and the
implied target u_j = (x_t - X_j) / t (AWM target is noise - clean); the common
factor t cancels in the ratio. For other weightings g_j is constant and
'ghuber' mode reduces to 'plain'.

Env: AWM_SC=1, AWM_SC_MODE=plain|ghuber (default plain), AWM_SC_ALPHA (default 0.1).
"""

import os

import torch


def settings():
    enabled = os.environ.get("AWM_SC", "0") == "1"
    mode = os.environ.get("AWM_SC_MODE", "plain")
    if mode not in ("plain", "ghuber"):
        raise ValueError(f"AWM_SC_MODE must be plain or ghuber, got {mode}")
    alpha = float(os.environ.get("AWM_SC_ALPHA", "0.1"))
    if alpha <= 0:
        raise ValueError("AWM_SC_ALPHA must be positive")
    return enabled, mode, alpha


def build_group_index(prompts):
    """prompts: list[str] (global, canonical order) -> LongTensor [N, G], -1 padded."""
    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault(p, []).append(i)
    g_max = max(len(v) for v in groups.values())
    out = torch.full((len(prompts), g_max), -1, dtype=torch.long)
    for members in groups.values():
        row = torch.tensor(members, dtype=torch.long)
        for i in members:
            out[i, : len(members)] = row
    return out


def posterior(xt, t, bank, mask, temperature):
    """xt [R,...], t [R], bank [R,G,...], mask [R,G] -> rho [R,G] float64, ess [R]."""
    r, g = mask.shape
    x = xt.reshape(r, 1, -1).float()
    bank_flat = bank.reshape(r, g, -1).float()
    tt = t.reshape(r, 1).double()
    sq = (x - (1.0 - tt).float().unsqueeze(-1) * bank_flat).square().sum(dim=-1).double()
    logits = (-sq / (2.0 * temperature * tt.square())).masked_fill(~mask, float("-inf"))
    rho = torch.softmax(logits, dim=1)
    rho = torch.where(mask, rho, torch.zeros_like(rho))
    ess = 1.0 / rho.square().sum(dim=1).clamp_min(1e-300)
    return rho, ess


def matching_weights(model_output, xt, t, bank, weighting, power):
    """g_j [R,G] (float64): weight of grad mse_j in the AWM matching loss, up to a row factor."""
    r, g = bank.shape[:2]
    if weighting != "ghuber":
        return torch.ones((r, g), dtype=torch.float64, device=bank.device)
    v = model_output.detach().reshape(r, 1, -1).float()
    x = xt.reshape(r, 1, -1).float()
    tt = t.reshape(r, 1, 1).float()
    u = (x - bank.reshape(r, g, -1).float()) / tt
    mse = (v - u).square().mean(dim=-1).double()
    return torch.pow(mse + 1e-10, power - 1.0)


def centered_advantages(adv, rho, bank_adv, mode, g=None):
    """adv [R], rho [R,G], bank_adv [R,G] -> (adv - m_hat, m_hat)."""
    a = bank_adv.double()
    if mode == "ghuber":
        w = rho * g
        m_hat = (w * a).sum(dim=1) / w.sum(dim=1).clamp_min(1e-300)
    else:
        m_hat = (rho * a).sum(dim=1)
    m_hat = m_hat.to(adv.dtype)
    return adv - m_hat, m_hat
