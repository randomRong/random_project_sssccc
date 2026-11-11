"""Training-efficiency summary for SD3.5 runs (read-only).

    python analysis/efficiency.py RUN_DIR [RUN_DIR ...] [--json out.json] [--curve-dir DIR]

Per run, from the files written by scripts/train.sh and the trainer:

    tensorboard/scalars.jsonl  stage timestamps -> per-iteration wall time and phases
    memory/rank-*.json         per-rank CUDA peak allocated / reserved over the whole run
    gpu_monitor.csv            device memory.used / utilization samples (all GPUs)
    launch.jsonl               one line per (re)start: wall-clock window, GPU count, config

An iteration is the interval between the last policy updates ("optimizer" records)
of consecutive outer epochs, as in GuidanceNFT Table 9. Phases inside an epoch:

    rollout+reward = train_reward - previous epoch's last optimizer record
    reference      = v5flow - train_reward                (GuidanceNFT only)
    policy         = last optimizer - (v5flow or train_reward)

Epochs that contain an inline evaluation, a checkpoint save (outer epoch divisible
by the config's save_freq) or a restart are excluded from the medians.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
from pathlib import Path

GIB = 1024**3


def _utc(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _quartiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    if len(values) == 1:
        return {"n": 1, "median": values[0], "q25": values[0], "q75": values[0]}
    q25, med, q75 = statistics.quantiles(values, n=4, method="inclusive")
    return {"n": len(values), "median": med, "q25": q25, "q75": q75}


def _save_freq(launches: list[dict]) -> int:
    for launch in reversed(launches):
        try:
            return int(json.loads(Path(launch["config"]).read_text())["training"]["save_freq"])
        except (OSError, KeyError, ValueError):
            continue
    return 0


def epochs_from_scalars(records: list[dict]) -> tuple[list[dict], list[dt.datetime]]:
    """Group stage records into outer epochs; also return v5flow pretrain timestamps."""

    epochs: list[dict] = []
    eval_pending = False
    pretrain_times = []
    for rec in sorted(records, key=lambda r: r["recorded_at_utc"]):
        t, stage = _utc(rec["recorded_at_utc"]), rec["stage"]
        if stage == "train_reward":
            epochs.append({
                "step": rec["step"],
                "epoch": int(rec["metrics"].get("train/epoch", rec["step"])),
                "reward_avg": rec["metrics"].get("train/reward_avg"),
                "t_reward": t, "t_v5": None, "t_opt": None, "eval": eval_pending,
            })
            eval_pending = False
        elif stage.startswith("eval"):
            eval_pending = True
        elif stage == "v5flow_pretrain":
            pretrain_times.append(t)
        elif epochs and stage == "v5flow":
            epochs[-1]["t_v5"] = t
        elif epochs and stage == "optimizer":
            epochs[-1]["t_opt"] = t
    return epochs, pretrain_times


def iteration_stats(epochs: list[dict], launches: list[dict], save_freq: int) -> dict:
    starts = [_utc(launch["launch_start_utc"]) for launch in launches]
    phases = {"iteration": [], "rollout_reward": [], "reference": [], "policy": []}
    excluded = 0
    for prev, cur in zip(epochs, epochs[1:]):
        if prev["t_opt"] is None or cur["t_opt"] is None:
            continue
        restarted = any(prev["t_opt"] < s < cur["t_opt"] for s in starts)
        saved = save_freq > 0 and cur["epoch"] % save_freq == 0
        if cur["eval"] or saved or restarted:
            excluded += 1
            continue
        policy_start = cur["t_v5"] or cur["t_reward"]
        phases["iteration"].append((cur["t_opt"] - prev["t_opt"]).total_seconds())
        phases["rollout_reward"].append((cur["t_reward"] - prev["t_opt"]).total_seconds())
        phases["policy"].append((cur["t_opt"] - policy_start).total_seconds())
        if cur["t_v5"] is not None:
            phases["reference"].append((cur["t_v5"] - cur["t_reward"]).total_seconds())
    out = {name: _quartiles(values) for name, values in phases.items()}
    out["excluded_epochs"] = excluded
    return out


def memory_stats(run: Path) -> dict:
    reports = [json.loads(p.read_text()) for p in sorted((run / "memory").glob("rank-*.json"))]
    if not reports:
        return {"ranks": 0}
    return {
        "ranks": len(reports),
        "gpu_name": reports[0].get("gpu_name"),
        "gpu_uuids": [r.get("gpu_uuid") for r in reports],
        "peak_allocated_gib_max": max(r["peak_memory_allocated_bytes"] for r in reports) / GIB,
        "peak_reserved_gib_max": max(r["peak_memory_reserved_bytes"] for r in reports) / GIB,
        "total_gib": reports[0]["total_memory_bytes"] / GIB,
    }


def monitor_stats(run: Path, launches: list[dict], uuids: list[str]) -> dict:
    path = run / "gpu_monitor.csv"
    if not path.exists() or not launches:
        return {"samples": 0}
    offset = launches[0].get("local_utc_offset", "+0000")
    tz = dt.timezone(dt.timedelta(hours=int(offset[:3]), minutes=int(offset[0] + offset[3:])))
    windows = [(_utc(l["launch_start_utc"]), _utc(l["launch_end_utc"])) for l in launches]
    # The run's GPUs: UUIDs from the memory reports; else CUDA_VISIBLE_DEVICES when it holds
    # UUIDs, or indices under PCI_BUS_ID ordering (only then do they match nvidia-smi).
    wanted = {u.replace("GPU-", "") for u in uuids if u}
    indices: set[str] = set()
    visible = [v.strip() for v in launches[-1].get("cuda_visible_devices", "").split(",") if v.strip()]
    if not wanted and visible and all(v.startswith("GPU-") for v in visible):
        wanted = {v.replace("GPU-", "") for v in visible}
    elif not wanted and visible and launches[-1].get("cuda_device_order") == "PCI_BUS_ID":
        indices = set(visible)
    if not wanted and not indices:
        return {"samples": 0, "note": "GPUs of this run unknown (no memory reports or identifiable CUDA_VISIBLE_DEVICES)"}
    peak_mib: dict[str, float] = {}
    util = []
    with path.open() as handle:
        for row in csv.reader(handle, skipinitialspace=True):
            if len(row) < 6 or row[0] == "timestamp":
                continue
            t = dt.datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz)
            uuid = row[2].replace("GPU-", "")
            if not any(a <= t <= b for a, b in windows) or (wanted and uuid not in wanted):
                continue
            if indices and row[1] not in indices:
                continue
            peak_mib[uuid] = max(peak_mib.get(uuid, 0.0), float(row[3]))
            util.append(float(row[5]))
    if not peak_mib:
        return {"samples": 0}
    return {
        "samples": len(util),
        "gpus": len(peak_mib),
        "device_peak_used_gib_max": max(peak_mib.values()) / 1024,
        "utilization_mean_pct": sum(util) / len(util),
        "matched_by": "uuid" if wanted else "pci_index",
    }


def summarize(run: Path) -> dict:
    launches = _read_jsonl(run / "launch.jsonl")
    epochs, pretrain = epochs_from_scalars(_read_jsonl(run / "tensorboard" / "scalars.jsonl"))
    wall = sum((_utc(l["launch_end_utc"]) - _utc(l["launch_start_utc"])).total_seconds() for l in launches)
    gpu_seconds = sum(
        (_utc(l["launch_end_utc"]) - _utc(l["launch_start_utc"])).total_seconds() * int(l["ngpu"])
        for l in launches
    )
    first_update = next((e["t_opt"] for e in epochs if e["t_opt"] is not None), None)
    memory = memory_stats(run)
    return {
        "run": run.name,
        "launches": len(launches),
        "exit_status": launches[-1]["exit_status"] if launches else None,
        "ngpu": int(launches[-1]["ngpu"]) if launches else None,
        "policy_epochs_logged": sum(e["t_opt"] is not None for e in epochs),
        "wall_hours": wall / 3600,
        "gpu_hours": gpu_seconds / 3600,
        "startup_to_first_update_s": (
            (first_update - _utc(launches[0]["launch_start_utc"])).total_seconds()
            if first_update and launches else None
        ),
        "v5_pretrain_span_s": (max(pretrain) - min(pretrain)).total_seconds() if len(pretrain) > 1 else None,
        "iteration_s": iteration_stats(epochs, launches, _save_freq(launches)),
        "memory": memory,
        "monitor": monitor_stats(run, launches, memory.get("gpu_uuids", [])),
        "_epochs": epochs,
        "_t0": _utc(launches[0]["launch_start_utc"]) if launches else None,
    }


def _fmt(q: dict) -> str:
    if not q["n"]:
        return "-"
    return f"{q['median']:.1f} [{q['q25']:.1f}, {q['q75']:.1f}]"


def _num(value, spec=".2f") -> str:
    return "-" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, help="write the full per-run summary here")
    parser.add_argument("--curve-dir", type=Path, help="write <run>_reward_vs_wallclock.csv files here")
    args = parser.parse_args()

    rows = [summarize(run) for run in args.runs]
    print("| run | GPUs | iter s median [IQR] (n) | rollout+reward s | reference s | policy s "
          "| wall h | GPU h | startup->1st update s | CUDA peak alloc / reserved GiB | device peak GiB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        it, mem, mon = r["iteration_s"], r["memory"], r["monitor"]
        print(
            f"| {r['run']} | {r['ngpu']} | {_fmt(it['iteration'])} ({it['iteration']['n']}) "
            f"| {_fmt(it['rollout_reward'])} | {_fmt(it['reference'])} | {_fmt(it['policy'])} "
            f"| {_num(r['wall_hours'])} | {_num(r['gpu_hours'])} | {_num(r['startup_to_first_update_s'], '.0f')} "
            f"| {_num(mem.get('peak_allocated_gib_max'), '.1f')} / {_num(mem.get('peak_reserved_gib_max'), '.1f')} "
            f"| {_num(mon.get('device_peak_used_gib_max'), '.1f')} |"
        )
    if args.curve_dir:
        args.curve_dir.mkdir(parents=True, exist_ok=True)
        for r in rows:
            with (args.curve_dir / f"{r['run']}_reward_vs_wallclock.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["step", "elapsed_hours", "reward_avg"])
                for e in r["_epochs"]:
                    if r["_t0"] is not None and e["reward_avg"] is not None:
                        writer.writerow([e["step"], (e["t_reward"] - r["_t0"]).total_seconds() / 3600, e["reward_avg"]])
    if args.json:
        args.json.write_text(json.dumps([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
                                        indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
