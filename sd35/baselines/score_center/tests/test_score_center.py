"""CPU tests for score centering: run with
    PYTHONPATH=<sd35 dir> python -m unittest discover -s baselines/score_center/tests
"""

import math
import unittest

import torch

from baselines.score_center import score_center as sc


def _grad(fn, v):
    v = v.clone().requires_grad_(True)
    fn(v).sum().backward()
    return v.grad


class GroupIndexTest(unittest.TestCase):
    def test_groups_and_padding(self):
        idx = sc.build_group_index(["a", "b", "a", "c", "a"])
        self.assertEqual(idx.shape, (5, 3))
        self.assertEqual(sorted(idx[0][idx[0] >= 0].tolist()), [0, 2, 4])
        self.assertEqual(idx[1].tolist(), [1, -1, -1])
        self.assertTrue(torch.equal(idx[0], idx[2]))


class WeightTest(unittest.TestCase):
    def test_constant_advantage_gives_unit_weights(self):
        w = sc.exponential_weights(torch.zeros(8), beta=1.0, clip=5.0)
        self.assertTrue(torch.allclose(w, torch.ones(8)))

    def test_monotone_and_mean_one(self):
        a = torch.tensor([-2.0, 0.0, 1.0, 9.0])
        w = sc.exponential_weights(a, beta=1.0, clip=5.0)
        self.assertAlmostEqual(w.mean().item(), 1.0, places=5)
        self.assertTrue(bool((w[1:] > w[:-1]).all()))
        # clipping: 9 -> 5
        raw = torch.exp(torch.tensor([-2.0, 0.0, 1.0, 5.0]))
        self.assertTrue(torch.allclose(w, raw / raw.mean(), atol=1e-6))


class PosteriorTest(unittest.TestCase):
    def test_matches_bruteforce_gaussian_posterior(self):
        torch.manual_seed(0)
        g, d = 5, 7
        bank = torch.randn(1, g, d)
        t = torch.tensor([0.6])
        xt = (1 - t) * bank[0, 2] + t * torch.randn(d)
        rho, ess = sc.posterior_responsibilities(xt[None], t, bank, torch.ones(1, g, dtype=torch.bool))
        logp = torch.stack([
            torch.distributions.Normal((1 - t) * bank[0, j], t).log_prob(xt).sum() for j in range(g)
        ]).double()
        ref = torch.softmax(logp, 0)
        self.assertTrue(torch.allclose(rho[0], ref, atol=1e-8))
        self.assertAlmostEqual(ess.item(), 1.0 / (ref ** 2).sum().item(), places=6)

    def test_mask_and_temperature(self):
        torch.manual_seed(1)
        bank = torch.randn(2, 4, 3)
        xt = torch.randn(2, 3)
        t = torch.tensor([0.5, 0.9])
        mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
        rho, _ = sc.posterior_responsibilities(xt, t, bank, mask)
        self.assertTrue(torch.all(rho[0, 2:] == 0))
        self.assertTrue(torch.allclose(rho.sum(1), torch.ones(2, dtype=rho.dtype)))
        _, ess_t1 = sc.posterior_responsibilities(xt, t, bank, mask, temperature=1.0)
        _, ess_t100 = sc.posterior_responsibilities(xt, t, bank, mask, temperature=100.0)
        self.assertTrue(bool((ess_t100 >= ess_t1 - 1e-9).all()))


class LossIdentityTest(unittest.TestCase):
    """Population gradient identities evaluated on an exact discrete posterior."""

    def setUp(self):
        torch.manual_seed(0)
        self.k, self.d = 6, 4
        self.u = torch.randn(self.k, self.d)          # targets of bank members at fixed z
        self.rho = torch.softmax(torch.randn(self.k), 0)  # exact posterior q(j | z)
        self.w = torch.rand(self.k) + 0.2
        self.v_ref = torch.randn(self.d)
        self.v = torch.randn(self.d)

    def expected_grad(self, centering, regularizer):
        m = (self.rho * self.w).sum()
        def f(v):
            vv = v.expand(self.k, self.d)
            out = sc.score_center_loss(
                prediction=vv, reference=self.v_ref.expand(self.k, self.d),
                target_velocity=self.u, weight=self.w, m_hat=m.expand(self.k),
                t=torch.full((self.k,), 0.5), centering=centering, regularizer=regularizer,
            ).per_example
            return (self.rho * out).sum() * self.d   # undo per-element mean
        return _grad(f, self.v), m

    def test_corrected_gradient(self):
        g, m = self.expected_grad(True, True)
        f_q = (self.rho[:, None] * self.u).sum(0)
        c_q = (self.rho[:, None] * self.w[:, None] * self.u).sum(0) - m * f_q
        self.assertTrue(torch.allclose(g, m * (self.v - self.v_ref) - c_q, atol=1e-5))

    def test_centered_without_regularizer_is_minus_covariance(self):
        g, m = self.expected_grad(True, False)
        f_q = (self.rho[:, None] * self.u).sum(0)
        c_q = (self.rho[:, None] * self.w[:, None] * self.u).sum(0) - m * f_q
        self.assertTrue(torch.allclose(g, -c_q, atol=1e-5))

    def test_uncentered_is_weighted_fm(self):
        g, m = self.expected_grad(False, True)
        wfm = (self.rho[:, None] * self.w[:, None] * (self.v - self.u)).sum(0)
        self.assertTrue(torch.allclose(g, wfm, atol=1e-5))

    def test_constant_reward_zero_gradient_at_reference(self):
        self.w = torch.ones(self.k)
        self.v = self.v_ref.clone()
        g, _ = self.expected_grad(True, True)
        self.assertTrue(torch.allclose(g, torch.zeros_like(g), atol=1e-6))
        # ...whereas plain weighted FM still pulls toward the rollout mean field.
        g_unc, _ = self.expected_grad(False, True)
        f_q = (self.rho[:, None] * self.u).sum(0)
        self.assertTrue(torch.allclose(g_unc, self.v_ref - f_q, atol=1e-5))

    def test_target_field(self):
        m = (self.rho * self.w).sum()
        f_q = (self.rho[:, None] * self.u).sum(0)
        f_star = (self.rho[:, None] * self.w[:, None] * self.u).sum(0) / m
        self.v = self.v_ref + f_star - f_q
        g, _ = self.expected_grad(True, True)
        self.assertTrue(torch.allclose(g, torch.zeros_like(g), atol=1e-5))


class NftModeTest(unittest.TestCase):
    """NFT with the centered advantage, checked on its velocity-space branches."""

    def setUp(self):
        torch.manual_seed(0)
        self.k, self.d = 6, 4
        self.u = torch.randn(self.k, self.d)
        self.rho = torch.softmax(torch.randn(self.k), 0)   # exact posterior over the bank at a fixed z
        self.r = sc.nft_mixing_weight(2.0 * torch.randn(self.k), adv_clip_max=5.0)
        self.v_ref = torch.randn(self.d)
        self.v = torch.randn(self.d)

    def nft_grad(self, r, beta):
        """Expected gradient of r*||v_pos - u||^2 + (1-r)*||v_neg - u||^2 over the posterior, / (2 beta^2)."""
        def f(v):
            pos = ((beta * v + (1 - beta) * self.v_ref - self.u) ** 2).sum(1)
            neg = (((1 + beta) * self.v_ref - beta * v - self.u) ** 2).sum(1)
            return (self.rho * (r * pos + (1 - r) * neg)).sum() / (2 * beta**2)
        return _grad(f, self.v)

    def moments(self, beta):
        a = (2 * self.r - 1) / beta                         # A = (2r - 1) / beta
        m = (self.rho * a).sum()
        f_q = (self.rho[:, None] * self.u).sum(0)
        c_q = (self.rho[:, None] * a[:, None] * self.u).sum(0) - m * f_q
        return m, f_q, c_q

    def centered(self, rho_rows):
        return sc.centered_nft_mixing_weight(self.r, rho_rows, self.r.expand(self.k, self.k))[0]

    def test_mixing_weight_matches_trainer_formula(self):
        adv = torch.tensor([-9.0, -5.0, 0.0, 2.5, 7.0])
        r = sc.nft_mixing_weight(adv, adv_clip_max=5.0)
        trainer = torch.clamp((torch.clamp(adv, -5.0, 5.0) / 5.0) / 2.0 + 0.5, 0, 1)
        self.assertTrue(torch.allclose(r, trainer))
        self.assertTrue(torch.allclose(r, torch.tensor([0.0, 0.0, 0.5, 0.75, 1.0])))

    def test_uncorrected_gradient(self):
        for beta in (1.0, 0.1):
            m, f_q, c_q = self.moments(beta)
            g = self.nft_grad(self.r, beta)
            self.assertTrue(torch.allclose(g, (self.v - self.v_ref) + m * (self.v_ref - f_q) - c_q, atol=1e-4))

    def test_centered_gradient_removes_distribution_matching(self):
        r_tilde = self.centered(self.rho.expand(self.k, self.k))
        for beta in (1.0, 0.1):
            _, _, c_q = self.moments(beta)
            g = self.nft_grad(r_tilde, beta)
            self.assertTrue(torch.allclose(g, (self.v - self.v_ref) - c_q, atol=1e-4))

    def test_constant_reward_and_collapsed_posterior_give_half(self):
        self.r = torch.full((self.k,), 0.5)
        self.assertTrue(torch.allclose(self.centered(self.rho.expand(self.k, self.k)), torch.full((self.k,), 0.5)))
        self.r = sc.nft_mixing_weight(2.0 * torch.randn(self.k), adv_clip_max=5.0)
        collapsed = torch.eye(self.k, dtype=torch.float64)  # each sample's posterior on itself
        self.assertTrue(torch.allclose(self.centered(collapsed), torch.full((self.k,), 0.5)))

    def test_temperature_is_alpha_times_dimension(self):
        torch.manual_seed(2)
        bank = torch.randn(1, 3, 4, 2, 2)
        t = torch.tensor([0.7])
        xt = (1 - t) * bank[0, 1] + t * torch.randn(4, 2, 2)
        temperature = sc.temperature_from_alpha(0.1, xt[None])
        self.assertAlmostEqual(temperature, 0.1 * 16)
        rho, _ = sc.posterior_responsibilities(xt[None], t, bank, torch.ones(1, 3, dtype=torch.bool), temperature=temperature)
        sq = ((xt - (1 - t) * bank[0]) ** 2).flatten(1).sum(1).double()
        self.assertTrue(torch.allclose(rho[0], torch.softmax(-sq / (2 * 0.1 * 16 * 0.49), 0), atol=1e-8))


class CenteringDiagnosticsTest(unittest.TestCase):
    def test_pure_time_weighting_gives_cos2_one(self):
        torch.manual_seed(3)
        a = torch.randn(8)
        t = torch.tensor([0.60] * 4 + [0.009] * 4)          # bins 3 and 0
        g = torch.where(t > 0.5, 0.8, 0.0)
        out = sc.centering_diagnostics(a, g * a, t, torch.ones(8))
        self.assertEqual(len(out), 5 * (len(sc.T_BIN_EDGES) - 1))
        self.assertAlmostEqual((out["sc_bin3_ta"] / out["sc_bin3_aa"]).item(), 0.8, places=5)
        cos2 = out["sc_bin3_ta"] ** 2 / (out["sc_bin3_aa"] * out["sc_bin3_tt"])
        self.assertAlmostEqual(cos2.item(), 1.0, places=5)
        self.assertEqual(out["sc_bin0_ta"].item(), 0.0)
        self.assertEqual(out["sc_bin5_n"].item(), 0.0)      # empty bins still reported

    def test_grid_points_land_in_distinct_bins(self):
        grid10 = [1.0, 0.960, 0.913, 0.858, 0.790, 0.707, 0.602, 0.465, 0.278, 0.009]
        grid5 = [1.0, 0.901, 0.751, 0.503, 0.009]
        for grid in (grid10, grid5):
            bins = [sum(x >= e for e in sc.T_BIN_EDGES[1:]) for x in grid]
            self.assertEqual(len(set(bins)), len(grid))


class DiagnosticsTest(unittest.TestCase):
    def test_bins(self):
        out = sc.ess_diagnostics(torch.tensor([1.0, 3.0, 5.0]), torch.tensor([0.1, 0.7, 0.95]), torch.tensor([6, 6, 6]))
        self.assertEqual(out["sc_count_t_hi"].item(), 1)
        self.assertEqual(out["sc_ess_t_hi_sum"].item(), 5.0)
        self.assertAlmostEqual(out["sc_ess_collapsed_fraction"].item(), 1 / 3, places=6)


if __name__ == "__main__":
    unittest.main()
