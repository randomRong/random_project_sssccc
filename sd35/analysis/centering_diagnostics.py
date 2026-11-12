"""Per-noise-level summary of the score_center (mode "nft") logging sums (read-only).

    python analysis/centering_diagnostics.py RUN_DIR [--windows 3]

Reads the `sc_bin{k}_*` sums from tensorboard/scalars.jsonl (written for mode "nft") and
prints, per noise bin and per window of updates:
    n      samples per logged update
    ESS    mean posterior effective sample size
    g      least-squares slope of a_centered on a (a = 2r - 1)
    cos2   squared cosine between a_centered and a; 1 means a_centered = g(t) * a exactly
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.score_center.score_center import T_BIN_EDGES  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--windows", type=int, default=3, help="split the updates into this many windows")
    args = parser.parse_args()

    records = []
    for line in (args.run / "tensorboard" / "scalars.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec["stage"] == "optimizer" and "train/sc_bin0_n" in rec["metrics"]:
            records.append(rec)
    if not records:
        raise SystemExit("no sc_bin* records (needs score_center.mode = nft)")
    bins = len(T_BIN_EDGES) - 1
    size = -(-len(records) // args.windows)
    for w in range(0, len(records), size):
        chunk = records[w : w + size]
        print(f"\nupdates {chunk[0]['step']}-{chunk[-1]['step']} ({len(chunk)} logged)")
        print(f"{'t range':>13} {'n':>7} {'ESS':>7} {'g':>7} {'cos2':>7}")
        for k in range(bins):
            tot = {f: sum(r["metrics"][f"train/sc_bin{k}_{f}"] for r in chunk) for f in ("n", "ess", "aa", "ta", "tt")}
            if tot["n"] == 0:
                continue
            g = tot["ta"] / tot["aa"] if tot["aa"] > 0 else float("nan")
            cos2 = tot["ta"] ** 2 / (tot["aa"] * tot["tt"]) if tot["aa"] > 0 and tot["tt"] > 0 else float("nan")
            print(f"[{T_BIN_EDGES[k]:.3f},{T_BIN_EDGES[k + 1]:.3f}) {tot['n'] / len(chunk):7.1f} "
                  f"{tot['ess'] / tot['n']:7.2f} {g:7.3f} {cos2:7.3f}")


if __name__ == "__main__":
    main()
