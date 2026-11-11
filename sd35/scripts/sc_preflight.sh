#!/usr/bin/env bash
# Pre-flight checks before the long curve_* runs (needs the conda env active and the
# GenEval assets staged). Stages run sequentially; each prints the efficiency table.
#   NGPU=4 [WS=4 BSZ=6] scripts/sc_preflight.sh [smoke] [eval] [timing]   (default: all three)
#
#   smoke   every method on its small_* config (incl. nft_sc): 2 updates, 4 prompt groups, no eval
#   eval    inline evaluation path (CFG 1 and 4, 32 GenEval samples, steps 1 and 2)
#           for NFT and GuidanceNFT
#   timing  the full per-update batch (48 groups x 24) for 3 updates, re-laid out to
#           WS GPUs x BSZ: peak memory and seconds per update; the GuidanceNFT
#           warm-up keeps its data but runs one epoch
#   tasks   OCR and PickScore reward/eval paths: NFT and GuidanceNFT curve configs,
#           4 updates with inline eval (32 samples, CFG 1 and 4); needs the OCR and
#           PickScore assets staged
#
# WS x BSZ must be a multiple of K (12 for small_*, 24 for curve_/full_) and divide
# the endpoints per update. Runs: $GUIDANCENFT_ASSETS/runs/diffusion_nft_sd35_v5/preflight-*
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${GUIDANCENFT_ASSETS:?set GUIDANCENFT_ASSETS}"
export NGPU="${NGPU:-4}"
WS="${WS:-$NGPU}"; BSZ="${BSZ:-6}"
RUNS="$GUIDANCENFT_ASSETS/runs/diffusion_nft_sd35_v5"
STAMP="$(date +%Y%m%d-%H%M%S)"
STAGES=("$@"); (( ${#STAGES[@]} )) || STAGES=(smoke eval timing)
mkdir -p "$RUNS"

run() {  # run <stage> <config-name> [make_smoke.py options]
  local stage="$1" name="$2"; shift 2
  local run="preflight-$stage-$name-$STAMP"
  local cfg="$RUNS/$run.config.json" log="$RUNS/$run.log"
  if ! python "$HERE/baselines/score_center/make_smoke.py" \
      "$HERE/baselines/score_center/configs/$name.json" "$cfg" --world-size "$WS" --bsz "$BSZ" "$@"; then
    echo "!!! config failed: $name"; return
  fi
  echo "=== [$stage] $name -> $run ($(date +%H:%M:%S))"
  if "$HERE/scripts/train.sh" "$cfg" "$run" > "$log" 2>&1; then
    echo "ok: $run"
  else
    echo "!!! FAILED: $run (tail of $log below)"; tail -n 30 "$log"
  fi
  STAGE_RUNS+=("$RUNS/$run")
}

for stage in "${STAGES[@]}"; do
  STAGE_RUNS=()
  case "$stage" in
    smoke)
      for m in nft_cfg1 nft_cfg4 guidancenft_cfg4 nft_sc_cfg4 wfm_cfg4 sc_cfg4; do run smoke "small_geneval_$m"; done ;;
    eval)
      for m in nft_cfg1 guidancenft_cfg4; do run eval "curve_geneval_$m" --eval-samples 32; done ;;
    timing)
      for name in curve_geneval_nft_cfg1 curve_geneval_nft_cfg4 curve_geneval_guidancenft_cfg4 curve_geneval_nft_sc_cfg4; do
        run timing "$name" --groups 0 --steps 3
      done ;;
    tasks)
      for task in ocr pickscore; do
        for m in nft_cfg1 guidancenft_cfg4; do run tasks "curve_${task}_$m" --steps 4 --eval-samples 32; done
      done ;;
    *) echo "unknown stage: $stage (smoke|eval|timing|tasks)" >&2; exit 2 ;;
  esac
  (( ${#STAGE_RUNS[@]} )) && python "$HERE/analysis/efficiency.py" "${STAGE_RUNS[@]}"
done
