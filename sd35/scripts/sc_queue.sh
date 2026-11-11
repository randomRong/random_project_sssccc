#!/usr/bin/env bash
# Run configs one after another on one GPU group (with the conda env active):
#   GPUS=0,1,2,3 nohup scripts/sc_queue.sh curve_geneval_nft_cfg1 curve_ocr_nft_cfg1 > q0.log 2>&1 &
# Each name is a JSON in baselines/score_center/configs/; its world_size must equal the number
# of GPUs in GPUS. GPU indices follow nvidia-smi (CUDA_DEVICE_ORDER=PCI_BUS_ID). Per-run logs go
# to $GUIDANCENFT_ASSETS/runs/diffusion_nft_sd35_v5/<config>-<stamp>.log; a failed run is
# reported and the queue moves on.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${GUIDANCENFT_ASSETS:?set GUIDANCENFT_ASSETS}" "${GPUS:?set GPUS, e.g. GPUS=0,1,2,3}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPUS"
export NGPU="$(tr ',' '\n' <<< "$GPUS" | grep -c .)"
RUNS="$GUIDANCENFT_ASSETS/runs/diffusion_nft_sd35_v5"; mkdir -p "$RUNS"
for name in "$@"; do
  cfg="$HERE/baselines/score_center/configs/$name.json"
  [[ -f "$cfg" ]] || { echo "!!! no such config: $cfg"; continue; }
  ws="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['world_size'])" "$cfg")" || { echo "!!! bad config: $name"; continue; }
  if [[ "$ws" != "$NGPU" ]]; then
    echo "!!! $name has world_size $ws but GPUS has $NGPU GPUs (regenerate with make_configs.py --curve-world-size $NGPU)"; continue
  fi
  stamp="$(date +%Y%m%d-%H%M%S)"
  echo "=== $(date '+%F %T') $name on GPUs $GPUS -> $RUNS/$name-$stamp"
  if "$HERE/scripts/train.sh" "$cfg" "$name-$stamp" > "$RUNS/$name-$stamp.log" 2>&1; then
    echo "ok: $name-$stamp ($(date '+%F %T'))"
  else
    echo "!!! FAILED: $name-$stamp ($(date '+%F %T')); tail of the log:"; tail -n 20 "$RUNS/$name-$stamp.log"
  fi
done
