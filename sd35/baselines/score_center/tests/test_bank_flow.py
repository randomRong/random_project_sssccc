"""Simulates the trainer's bank bookkeeping for world_size=2 without torch.distributed."""

import unittest

import numpy as np
import torch

from baselines.score_center import score_center as sc


class BankFlowTest(unittest.TestCase):
    def test_rank_major_indexing_survives_shuffle(self):
        torch.manual_seed(0)
        world, per_rank, k = 2, 6, 4                     # 12 samples, 3 prompts x 4
        prompts = [f"p{i % 3}" for i in range(world * per_rank)]
        rng = np.random.default_rng(0)
        rng.shuffle(prompts)                              # prompts scattered across ranks
        latents = torch.randn(world * per_rank, 2, 3, 3)
        adv = torch.randn(world * per_rank)
        group = sc.build_group_index(prompts)
        w_all = sc.exponential_weights(adv, beta=1.0, clip=5.0)
        for rank in range(world):
            gidx = torch.arange(rank * per_rank, (rank + 1) * per_rank)
            perm = torch.randperm(per_rank)
            gidx = gidx[perm]                             # trainer shuffles all keys with one perm
            local_latents = latents[rank * per_rank:(rank + 1) * per_rank][perm]
            members = group[gidx]
            mask = members >= 0
            for row, g in enumerate(gidx.tolist()):
                mem = members[row][mask[row]].tolist()
                self.assertIn(g, mem)
                self.assertEqual(len(mem), k)
                self.assertTrue(all(prompts[m] == prompts[g] for m in mem))
                self.assertTrue(torch.equal(latents[g], local_latents[row]))
            # low noise: posterior concentrates on the sample itself -> m_hat ~ W_i
            t = torch.full((per_rank,), 0.02)
            xt = (1 - t.view(-1, 1, 1, 1)) * local_latents + t.view(-1, 1, 1, 1) * torch.randn_like(local_latents)
            rho, ess = sc.posterior_responsibilities(xt, t, latents[members.clamp_min(0)], mask)
            m_hat = sc.posterior_mean_weight(rho, w_all[members.clamp_min(0)])
            self.assertTrue(torch.allclose(m_hat, w_all[gidx], atol=1e-4))
            self.assertTrue(bool((ess < 1.01).all()))
            # high noise: posterior ~ uniform over the prompt group -> m_hat ~ group mean
            t = torch.full((per_rank,), 0.999)
            xt = (1 - t.view(-1, 1, 1, 1)) * local_latents + t.view(-1, 1, 1, 1) * torch.randn_like(local_latents)
            rho, ess = sc.posterior_responsibilities(xt, t, latents[members.clamp_min(0)], mask)
            m_hat = sc.posterior_mean_weight(rho, w_all[members.clamp_min(0)])
            group_mean = torch.stack([w_all[members[r][mask[r]]].mean() for r in range(per_rank)])
            self.assertTrue(torch.allclose(m_hat, group_mean, atol=1e-2))
            self.assertTrue(bool((ess > 3.9).all()))


if __name__ == "__main__":
    unittest.main()
