#!/usr/bin/env bash
# Usage: scripts/sc_run.sh <config-name> [run-suffix]
#   e.g. NGPU=4 scripts/sc_run.sh small_geneval_sc_cfg4
# NGPU must equal the config's world_size (small_/const_: 4, full_: 2 by default).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="$1"; SUFFIX="${2:-$(date +%Y%m%d-%H%M%S)}"
CFG="$HERE/baselines/score_center/configs/$NAME.json"
WS="$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['world_size'])" "$CFG")"
export NGPU="${NGPU:-$WS}"
exec "$HERE/scripts/train.sh" "$CFG" "$NAME-$SUFFIX"
