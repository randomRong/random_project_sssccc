#!/usr/bin/env bash
# Usage: scripts/train.sh <config.json> <run-name> [extra --config.* overrides]
# Trains SD3.5-Medium with LoRA under NFT (cfg1 / cfg1_dual / cfg4_rollout) or
# GuidanceNFT (v5flow learned center) on NGPU GPUs (default 2, as in the paper).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
RUN_NAME="$2"; shift 2
: "${GUIDANCENFT_ASSETS:?set GUIDANCENFT_ASSETS to the asset root}"
set -a
source "$HERE/baselines/diffusion_nft/scripts/assets_env.sh"
set +a
export DIFFUSION_NFT_OFFLINE="${DIFFUSION_NFT_OFFLINE:-1}" WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=false
export DIFFUSION_NFT_CONFIG_SHA256="$(sha256sum "$CONFIG" | cut -d" " -f1)"  # recorded in center checkpoints
export PYTHONPATH="$DIFFUSION_NFT_UPSTREAM_ROOT:$HERE:${PYTHONPATH:-}"
RUN_DIR="$GUIDANCENFT_ASSETS/runs/diffusion_nft_sd35_v5/$RUN_NAME"
mkdir -p "$RUN_DIR"

# Efficiency records, summarized by analysis/efficiency.py: per-rank CUDA peak memory
# (written by the trainer at exit), device memory/utilization every
# GPU_MONITOR_INTERVAL seconds, and one launch line per (re)start. Files are appended
# so a resumed run keeps its history.
export DIFFUSION_NFT_MEMORY_REPORT_DIR="${DIFFUSION_NFT_MEMORY_REPORT_DIR:-$RUN_DIR/memory}"
LAUNCH_START="$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)"
MONITOR_PID=""
if command -v nvidia-smi >/dev/null; then
  GPU_CSV="$RUN_DIR/gpu_monitor.csv"
  [[ -s "$GPU_CSV" ]] || echo "timestamp, index, uuid, memory.used [MiB], memory.total [MiB], utilization.gpu [%]" > "$GPU_CSV"
  # Polls while this shell is alive, so it cannot outlive the run.
  ( while kill -0 $$ 2>/dev/null; do
      nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu \
        --format=csv,noheader,nounits 2>/dev/null || true
      sleep "${GPU_MONITOR_INTERVAL:-2}"
    done ) >> "$GPU_CSV" &
  MONITOR_PID=$!
fi
record_launch() {
  local status=$?
  [[ -n "$MONITOR_PID" ]] && kill "$MONITOR_PID" 2>/dev/null
  printf '{"launch_start_utc": "%s", "launch_end_utc": "%s", "exit_status": %d, "ngpu": %d, "hostname": "%s", "cuda_visible_devices": "%s", "cuda_device_order": "%s", "local_utc_offset": "%s", "config": "%s", "config_sha256": "%s"}\n' \
    "$LAUNCH_START" "$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)" "$status" "${NGPU:-2}" "$(hostname)" \
    "${CUDA_VISIBLE_DEVICES:-}" "${CUDA_DEVICE_ORDER:-}" "$(date +%z)" "$CONFIG" "$DIFFUSION_NFT_CONFIG_SHA256" >> "$RUN_DIR/launch.jsonl"
}
trap record_launch EXIT

cd "$DIFFUSION_NFT_UPSTREAM_ROOT"
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NGPU:-2}" \
  scripts/train_nft_sd3.py \
  --config "$HERE/baselines/diffusion_nft_sd35_v5/config/v5flow.py:$CONFIG" \
  --config.pretrained.model="$SD35_MODEL_DIR" \
  --config.pretrained.local_files_only=True \
  --config.save_dir="$RUN_DIR/train" \
  --config.logdir="$RUN_DIR/wandb" \
  --config.tensorboard_dir="$RUN_DIR/tensorboard" \
  --config.inline_preview_dir="$RUN_DIR/previews" \
  --config.run_name="$RUN_NAME" "$@"
