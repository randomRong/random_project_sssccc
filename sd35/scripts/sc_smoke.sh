#!/usr/bin/env bash
# Usage: scripts/sc_smoke.sh <config-name> [NGPU]
#   e.g. scripts/sc_smoke.sh small_geneval_sc_cfg4
# Two policy updates, 4 prompt groups, no evaluation. Checks the full pipeline.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="$1"; export NGPU="${2:-${NGPU:-4}}"
: "${GUIDANCENFT_ASSETS:?set GUIDANCENFT_ASSETS}"
SRC="$HERE/baselines/score_center/configs/$NAME.json"
RUN="smoke-$NAME-$(date +%Y%m%d-%H%M%S)"
DST="$GUIDANCENFT_ASSETS/runs/diffusion_nft_sd35_v5/$RUN.smoke_config.json"
mkdir -p "$(dirname "$DST")"
python "$HERE/baselines/score_center/make_smoke.py" "$SRC" "$DST"
exec "$HERE/scripts/train.sh" "$DST" "$RUN"
