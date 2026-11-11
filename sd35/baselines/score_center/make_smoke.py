"""Derive a short smoke config from any small_/const_/curve_/full_ config.

    python make_smoke.py SRC DST                      # 2 updates, 4 prompt groups, no eval
    python make_smoke.py SRC DST --eval-samples 32    # also inline eval (CFG of the source) at steps 1 and 2
    python make_smoke.py SRC DST --groups 0 --steps 3 --world-size 4 --bsz 6
        # timing / memory probe: keep the full per-update batch, re-lay out to 4 GPUs x 6

Re-layout rescales the v5 warm-up batch counts so its endpoint count is unchanged.
With --groups 0 the warm-up keeps its data and runs --warmup-epochs epochs;
otherwise it is shrunk to two tiny batches.
"""

import argparse
import json

from make_configs import _rescale_warmup

parser = argparse.ArgumentParser()
parser.add_argument("source")
parser.add_argument("target")
parser.add_argument("--steps", type=int, default=2)
parser.add_argument("--groups", type=int, default=4, help="prompt groups per update; 0 keeps the source's")
parser.add_argument("--eval-samples", type=int, default=0, help="inline eval samples per CFG scale; 0 disables eval")
parser.add_argument("--world-size", type=int, default=0)
parser.add_argument("--bsz", type=int, default=0)
parser.add_argument("--warmup-epochs", type=int, default=1)
args = parser.parse_args()

c = json.load(open(args.source))
s = c["sampling"]
warm = c.get("v5flow", {}).get("warmup")
warm_on = bool(c.get("v5flow", {}).get("enabled") and warm and warm.get("enabled"))
if args.world_size or args.bsz:
    if not (args.world_size and args.bsz):
        parser.error("--world-size and --bsz go together")
    if warm_on:
        _rescale_warmup(warm, c["world_size"] * s["max_train_batch_size"], args.world_size * args.bsz)
    c["world_size"], s["max_train_batch_size"] = args.world_size, args.bsz
if args.groups:
    s["num_groups"] = args.groups
k, per_step = s["num_image_per_prompt"], c["world_size"] * s["max_train_batch_size"]
if per_step % k or s["num_groups"] * k % per_step:
    parser.error(f"world_size x bsz = {per_step} must be a multiple of K={k} and divide {s['num_groups'] * k}")

c["training"].update(max_train_steps=args.steps, save_freq=0)
if args.eval_samples:
    c["training"]["eval_freq"] = 1
    c["evaluation"].update(inline_at_final=True, inline_max_samples=args.eval_samples, save_images=True)
else:
    c["training"]["eval_freq"] = 0
    c["evaluation"].update(inline_at_final=False, save_images=False)
if warm and warm.get("enabled"):
    if args.groups:
        warm.update(num_inner_epochs=1, num_rollout_batches=2, num_holdout_batches=1,
                    gradient_accumulation_steps=2)
    else:
        warm["num_inner_epochs"] = args.warmup_epochs
json.dump(c, open(args.target, "w"), indent=2)
