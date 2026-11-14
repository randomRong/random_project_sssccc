"""Generate every score-centering experiment config from the GuidanceNFT paper configs.

    python baselines/score_center/make_configs.py      # writes baselines/score_center/configs/*.json

Families
  small_*  : 4-GPU (e.g. 4xL40S) small-scale validation, GenEval, 60 updates
  const_*  : constant-reward diagnostic (E2), GenEval prompts, 30 updates
  full_*   : paper-scale (2xH200 geometry, K=24, 48 groups, 200 updates).
             NFT-cfg1 and GuidanceNFT full runs reuse the original
             GuidanceNFT configs / released checkpoints and are NOT regenerated.
  curve_*  : paper-scale NFT-family runs re-laid out for 4x 80GB GPUs (--curve-world-size,
             --curve-bsz) with inline eval at CFG 1/4 every ~25 updates, for training
             curves (the released checkpoints carry no training logs): GenEval, OCR
             (Table-1 settings), PickScore, and curve_geneval5_* (Figure 3, 5-step).
  curve14_*: curve_* GenEval/PickScore NFT-family runs with 14-step rollouts, rollout CFG 4.5
             and inline eval at CFG 1/4.5.
Methods
  nft_cfg1          NFT, CFG-1 rollouts (released objective)
  nft_cfg4          NFT trained directly on CFG-4 rollouts (cfg4_rollout, old center)
  guidancenft_cfg4  GuidanceNFT (learned v5 center), CFG-4 rollouts
  nft_sc_cfg4       NFT with the score-centered advantage (score_center.mode=nft), CFG-4 rollouts
  nft_sc_cfg1       nft_sc with CFG-1 rollouts
  nft_cfg4p5        nft_cfg4 with rollout CFG 4.5 (rollout_guidance_scale)
  nft_sc_cfg4p5     nft_sc_cfg4 with rollout CFG 4.5
  guidancenft_cfg4p5 guidancenft_cfg4 with rollout CFG 4.5
  wfm_cfg4          uncentered reward-weighted FM (score_center.centering=false)
  sc_cfg4           score-centered weighted FM + m/2 reference penalty
  sc_cfg1           sc_cfg4 with CFG-1 rollouts
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "diffusion_nft_sd35_v5" / "config"
OUT = HERE / "configs"

TEMPLATES = {
    "geneval": {
        "cfg1": "cfg_geneval_b24_g48_steps10_cfg1_u200_eval50.json",
        "v5": "cfg_geneval_b24_g48_steps10_cfg4_v5flow_pretrain100_u200_eval100.json",
    },
    "learned3": {
        "cfg1": "cfg_learned3_b24_g48_steps10_cfg1_u200_eval25.json",
        "v5": "cfg_learned3_b24_g48_steps10_cfg4_v5flow_pretrain100_u200_eval25.json",
    },
    "ocr": {  # GuidanceNFT Table 1 / DiffusionNFT OCR settings: beta 0.1, 2 updates per rollout batch, decay 2
        "cfg1": "cfg_ocr_b24_g48_steps10_cfg1_u200.json",
        "v5": "cfg_ocr_b24_g48_steps10_cfg4_v5flow_pretrain100_u200.json",
    },
    "pickscore": {  # the PickScore runs of GuidanceNFT's seven-reward matrix (config SHA-256 matches)
        "cfg1": "cfg_pickscore_b24_g48_steps10_cfg1_u100_eval50.json",
        "v5": "cfg_pickscore_b24_g48_steps10_cfg4_v5flow_pretrain100_u100_eval50.json",
    },
}
# Inline-eval block for configs written in the legacy evaluation schema (OCR u200); taken
# verbatim from the explicit-schema OCR config. The schema only depends on these keys.
EXPLICIT_EVALUATION = {"ocr": "cfg_ocr_b24_g48_steps10_cfg1_u100_eval50.json"}

SCORE_CENTER = {
    "enabled": True,
    "weight_beta": 1.0,
    "temperature": 1.0,
    "centering": True,
    "regularizer": True,
    "time_weight": "none",
    "loss_scale": 1.0,
    "normalize_weights": True,
}
# Centered NFT advantage, posterior temperature T = alpha * D.
SC_NFT = {"enabled": True, "mode": "nft", "alpha": 0.1}


def load(name):
    return json.loads((PAPER / name).read_text())


def method(task: str, name: str) -> dict:
    cfg1 = load(TEMPLATES[task]["cfg1"])
    if name == "nft_cfg1":
        return cfg1
    if name == "nft_cfg4":
        c = copy.deepcopy(cfg1)
        c["cfg_mode"] = "cfg4_rollout"
        return c
    if name == "guidancenft_cfg4":
        return load(TEMPLATES[task]["v5"])
    if name in {"sc_cfg4", "sc_cfg1", "wfm_cfg4"}:
        c = copy.deepcopy(cfg1)
        c["task"] = c["task"].replace("control-", "")
        c["cfg_mode"] = "cfg1" if name == "sc_cfg1" else "cfg4_rollout"
        c["score_center"] = dict(SCORE_CENTER, centering=(name != "wfm_cfg4"))
        return c
    if name in {"nft_sc_cfg4", "nft_sc_cfg1"}:
        return with_sc_nft(cfg1, "cfg1" if name == "nft_sc_cfg1" else "cfg4_rollout")
    raise KeyError(name)


def with_sc_nft(c: dict, cfg_mode: str) -> dict:
    """An NFT (old-center) config with the score-centered advantage; training keys unchanged."""
    c = copy.deepcopy(c)
    c["task"] = c["task"].replace("control-", "")
    c["cfg_mode"] = cfg_mode
    c["score_center"] = dict(SC_NFT)
    return c


SMALL_BSZ = 6  # per-GPU micro-batch; 3 is the other legal value for K=12 on 4 GPUs


def _rescale_warmup(warm: dict, old_per_step: int, new_per_step: int):
    """Keep the v5 warm-up endpoint count and update count when world_size x bsz changes.

    A warm-up batch holds world_size x bsz endpoints and one update accumulates
    gradient_accumulation_steps batches, so all three batch counts scale together.
    """
    for key in ("num_rollout_batches", "num_holdout_batches", "gradient_accumulation_steps"):
        endpoints = warm[key] * old_per_step
        if endpoints % new_per_step:
            raise ValueError(f"v5flow.warmup.{key}: {endpoints} endpoints do not split into batches of {new_per_step}")
        warm[key] = endpoints // new_per_step


def small(c: dict, *, steps=60, every=20) -> dict:
    c = copy.deepcopy(c)
    c["world_size"] = 4
    c["sampling"].update(num_image_per_prompt=12, num_groups=16, max_train_batch_size=SMALL_BSZ, test_batch_size=8)
    c["training"].update(max_train_steps=steps, save_freq=every, eval_freq=every, latest_save_freq=1)
    if c["training"]["gradient_steps_per_epoch"] != 1:
        c["training"]["gradient_steps_per_epoch"] = 1
    ev = c["evaluation"]
    ev.update(auto_submit=False, save_images=True, batch_size=8, guidance_scales=[1.0, 4.0],
              inline_max_samples=256, inline_at_final=True)
    warm = c.get("v5flow", {}).get("warmup")
    if c.get("v5flow", {}).get("enabled") and warm and warm.get("enabled"):
        warm.update(num_rollout_batches=8, num_holdout_batches=2, num_inner_epochs=20,
                    gradient_accumulation_steps=8)
        _rescale_warmup(warm, 4 * 6, 4 * SMALL_BSZ)  # the counts above assume micro-batch 6
    return c


CURVE_WS, CURVE_BSZ = 4, 12  # 4x 80GB GPUs (H100/A100); 4x12 = the paper's 2x24 per micro-step
# GuidanceNFT Figure 3(b): five-step CFG-4 rollouts, same settings apart from the loss center.
FIG3 = {
    "nft_cfg1": "cfg_geneval_b24_g48_steps5_cfg1_u200_eval100.json",
    "nft_cfg4": "cfg_geneval_b24_g48_steps5_cfg4_rollout_u200_eval100.json",
    "analytic_cfg4": "cfg_geneval_b24_g48_steps5_cfg4_shifted_center_u200_eval100.json",
    "guidancenft_cfg4": "cfg_geneval_b24_g48_steps5_cfg4_v5flow_u200_eval100.json",
}
# Inline-eval subset per eval dataset, about a quarter of each test set: the first 553 GenEval
# rows are tag-balanced; the first 256 OCR rows are distinct prompts; the first 250 DrawBench
# rows cover 151 of its 200 prompts. Final numbers use the full sets (evaluation matrix).
CURVE_EVAL_SAMPLES = {"geneval": 553, "ocr": 256, "drawbench": 250}


def _cadence(max_steps: int, steps_per_epoch: int, every: int) -> int:
    """Largest eval interval <= every that divides max_steps and lands on epoch starts.

    Inline evaluation fires when global_step % eval_freq == 0 at the start of an outer
    epoch, and global_step advances by gradient_steps_per_epoch per epoch.
    """
    ok = [d for d in range(steps_per_epoch, every + 1, steps_per_epoch) if max_steps % d == 0]
    if not ok:
        raise ValueError(f"no eval interval <= {every} divides {max_steps} in steps of {steps_per_epoch}")
    return max(ok)


def curve(c: dict, task: str, *, world_size: int, bsz: int, every=25, eval_cfg=4.0) -> dict:
    """Paper-scale run with dense inline evaluation, for training curves.

    Only the parallel geometry, the evaluation block and the eval/save cadence differ
    from the paper config. The trainer accumulates every micro-batch of an epoch into
    one update, so world_size and bsz do not change what each update sees. Legacy-schema
    configs get the explicit evaluation block of the same task; training keys are untouched.
    """
    c = copy.deepcopy(c)
    if "dataset" not in c["evaluation"]:
        c["evaluation"] = load(EXPLICIT_EVALUATION[task])["evaluation"]
    s = c["sampling"]
    k, per_step = s["num_image_per_prompt"], world_size * bsz
    if per_step % k or s["num_groups"] * k % per_step:
        raise ValueError(f"world_size x bsz = {per_step} must be a multiple of K={k} "
                         f"and divide {s['num_groups'] * k} endpoints")
    warm = c.get("v5flow", {}).get("warmup")
    if c.get("v5flow", {}).get("enabled") and warm and warm.get("enabled"):
        _rescale_warmup(warm, c["world_size"] * s["max_train_batch_size"], per_step)
    c["world_size"] = world_size
    s["max_train_batch_size"] = bsz
    t = c["training"]
    eval_steps = _cadence(t["max_train_steps"], t["gradient_steps_per_epoch"], every)
    # save_freq counts outer epochs, eval_freq counts policy updates.
    t.update(save_freq=eval_steps // t["gradient_steps_per_epoch"], eval_freq=eval_steps)
    c["evaluation"].update(auto_submit=False, guidance_scales=[1.0, eval_cfg],
                           inline_max_samples=CURVE_EVAL_SAMPLES[c["evaluation"]["dataset"]],
                           inline_at_final=True)
    return c


def full(c: dict) -> dict:
    c = copy.deepcopy(c)
    if "dataset" in c["evaluation"]:  # explicit schema (GenEval / Learned3)
        c["evaluation"].update(auto_submit=False, guidance_scales=[1.0, 4.0])
    else:  # legacy schema (OCR paper config): no inline evaluation
        c["evaluation"].update(auto_submit=False)
    return c


def write(name: str, c: dict):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(c, indent=2) + "\n")
    return name


def main():
    import argparse

    global SMALL_BSZ
    parser = argparse.ArgumentParser()
    parser.add_argument("--small-bsz", type=int, default=6, choices=[3, 6],
                        help="per-GPU micro-batch for small_*/const_* (use 3 if 6 OOMs on 48GB)")
    parser.add_argument("--curve-world-size", type=int, default=CURVE_WS, help="GPUs per curve_* run")
    parser.add_argument("--curve-bsz", type=int, default=CURVE_BSZ, help="per-GPU micro-batch for curve_*")
    args = parser.parse_args()
    SMALL_BSZ = args.small_bsz
    written = []
    for m in ["nft_cfg1", "nft_cfg4", "guidancenft_cfg4", "wfm_cfg4", "sc_cfg4", "sc_cfg1", "nft_sc_cfg4"]:
        written.append(write(f"small_geneval_{m}", small(method("geneval", m))))
    for m in ["nft_cfg4", "wfm_cfg4", "sc_cfg4"]:
        c = small(method("geneval", m), steps=30, every=10)
        c["training"]["constant_reward"] = True
        written.append(write(f"const_geneval_{m}", c))
    for task in ["geneval", "learned3", "ocr"]:
        for m in ["nft_cfg4", "wfm_cfg4", "sc_cfg4", "sc_cfg1"]:
            if task != "geneval" and m in {"wfm_cfg4", "sc_cfg1"}:
                continue
            written.append(write(f"full_{task}_{m}", full(method(task, m))))
    for task in ["geneval", "ocr", "pickscore"]:
        for m in ["nft_cfg1", "nft_cfg4", "guidancenft_cfg4", "nft_sc_cfg4"] + (["nft_sc_cfg1"] if task == "geneval" else []):
            c = curve(method(task, m), task, world_size=args.curve_world_size, bsz=args.curve_bsz)
            written.append(write(f"curve_{task}_{m}", c))
    fig3 = {m: load(name) for m, name in FIG3.items()}
    fig3["nft_sc_cfg4"] = with_sc_nft(fig3["nft_cfg4"], "cfg4_rollout")  # five-step comparison plus nft_sc
    for m, c in fig3.items():
        c = curve(c, "geneval", world_size=args.curve_world_size, bsz=args.curve_bsz)
        written.append(write(f"curve_geneval5_{m}", c))
    # 100-update versions of the five-step comparison, plus an alpha sweep of nft_sc
    for alpha, tag in [(0.01, "_a0p01"), (1.0, "_a1")]:
        fig3[f"nft_sc{tag}_cfg4"] = copy.deepcopy(fig3["nft_sc_cfg4"])
        fig3[f"nft_sc{tag}_cfg4"]["score_center"]["alpha"] = alpha
    for m, c in fig3.items():
        c = copy.deepcopy(c)
        c["training"]["max_train_steps"] = 100
        c = curve(c, "geneval", world_size=args.curve_world_size, bsz=args.curve_bsz)
        written.append(write(f"curve_geneval5u100_{m}", c))
    # 14-step rollouts at rollout CFG 4.5, evaluated at CFG 1 and 4.5
    for task in ["geneval", "pickscore"]:
        for m in ["nft_cfg1", "nft_cfg4", "nft_sc_cfg4", "guidancenft_cfg4"]:
            c = copy.deepcopy(method(task, m))
            c["sampling"]["rollout_steps"] = 14
            if m != "nft_cfg1":
                c["rollout_guidance_scale"] = 4.5
            name = f"curve14_{task}_{m.replace('cfg4', 'cfg4p5')}"
            written.append(write(name, curve(c, task, world_size=args.curve_world_size, bsz=args.curve_bsz, eval_cfg=4.5)))
            if m == "guidancenft_cfg4":  # 8-GPU layout of the slowest run, same samples per update
                written.append(write(f"{name}_ws8", curve(c, task, world_size=8, bsz=args.curve_bsz, eval_cfg=4.5)))
    print("\n".join(written))


if __name__ == "__main__":
    main()
