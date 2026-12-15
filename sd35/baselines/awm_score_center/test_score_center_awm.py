import sys, torch
# Usage: python test_score_center_awm.py AWM_REPO/advantage_weighted_matching  (after copying score_center_awm.py into flow_grpo/)
sys.path.insert(0, sys.argv[1])
from flow_grpo import score_center_awm as sc
torch.manual_seed(0)
prompts = ["a"] * 4 + ["b"] * 3 + ["a"] * 2          # repeated prompt across slots
gi = sc.build_group_index(prompts)
assert gi.shape == (9, 6) and set(gi[0][gi[0] >= 0].tolist()) == {0, 1, 2, 3, 7, 8}
assert set(gi[5][gi[5] >= 0].tolist()) == {4, 5, 6}
N, D = 9, (4, 8, 8)
X = torch.randn(N, *D); A = torch.randn(N)
rows = torch.tensor([0, 5, 8]); t = torch.tensor([0.3, 0.7, 0.95])
eps = torch.randn(3, *D)
xt = (1 - t.view(-1, 1, 1, 1)) * X[rows] + t.view(-1, 1, 1, 1) * eps
mem = gi[rows]; mask = mem >= 0; safe = mem.clamp_min(0)
T = 0.1 * xt[0].numel()
rho, ess = sc.posterior(xt, t, X[safe], mask, T)
assert torch.allclose(rho.sum(1), torch.ones(3, dtype=torch.float64)) and (rho[~mask] == 0).all()
# constant advantage -> zero after centering (both modes)
v = torch.randn(3, *D)
g = sc.matching_weights(v, xt, t, X[safe], "ghuber", 0.5)
for mode, gg in (("plain", None), ("ghuber", g)):
    out, m = sc.centered_advantages(torch.full((3,), 0.7), rho, torch.full((3, 6), 0.7), mode, gg)
    assert out.abs().max() < 1e-6, (mode, out)
# implied target for self equals AWM target (noise - clean)
u_self = (xt[0] - X[0]) / t[0]
assert torch.allclose(u_self, eps[0] - X[0], atol=1e-5)
# ghuber weight matches autograd of AWM's ghuber matching term (up to the row factor t)

vv = v[0].clone().requires_grad_(True)
mse = (vv - u_self).square().mean()
lp = -(torch.pow(mse + 1e-10, 0.5) - 1e-5) * t[0] / 0.5
lp.backward()
grad_expected = -t[0] * mse.detach() ** (-0.5) * 2 * (v[0] - u_self) / u_self.numel()
assert torch.allclose(vv.grad, grad_expected, rtol=1e-4, atol=1e-7)
# which bank column is self for row 0? compare g there
col = (mem[0] == 0).nonzero()[0, 0]
assert torch.allclose(g[0, col].float(), (mse.detach() + 1e-10) ** (-0.5), rtol=1e-4)
# option (a) zero-mean property: sum_j rho_j g_j (A_j - m_hat) = 0
out, m = sc.centered_advantages(A[rows], rho, A[safe].double(), "ghuber", g)
res = (rho * g * (A[safe].double() - m.double().unsqueeze(1))).sum(1)
assert res.abs().max() < 1e-6, res  # m_hat cast to float32
# Uniform weighting -> ghuber mode equals plain
g1 = sc.matching_weights(v, xt, t, X[safe], "Uniform", 0.5)
o1, _ = sc.centered_advantages(A[rows], rho, A[safe], "ghuber", g1)
o2, _ = sc.centered_advantages(A[rows], rho, A[safe], "plain")
assert torch.allclose(o1, o2, atol=1e-6)
print("ess", ess.tolist())
print("ALL TESTS PASSED")
