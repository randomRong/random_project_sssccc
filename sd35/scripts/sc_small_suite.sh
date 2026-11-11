#!/usr/bin/env bash
# Small-scale validation on one 4-GPU box, run sequentially.
#   STAGE=smoke  scripts/sc_small_suite.sh   # ~2 updates per method (pipeline check)
#   STAGE=const  scripts/sc_small_suite.sh   # E2 constant-reward diagnostic (3 runs x 30 updates)
#   STAGE=small  scripts/sc_small_suite.sh   # GenEval comparison (5 runs x 60 updates)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NGPU="${NGPU:-4}"
STAGE="${STAGE:-smoke}"
case "$STAGE" in
  smoke) LIST="small_geneval_nft_cfg1 small_geneval_nft_cfg4 small_geneval_wfm_cfg4 small_geneval_sc_cfg4 small_geneval_guidancenft_cfg4" ;;
  const) LIST="const_geneval_sc_cfg4 const_geneval_wfm_cfg4 const_geneval_nft_cfg4" ;;
  small) LIST="small_geneval_sc_cfg4 small_geneval_nft_cfg4 small_geneval_nft_cfg1 small_geneval_wfm_cfg4 small_geneval_guidancenft_cfg4" ;;
  *) echo "STAGE must be smoke|const|small" >&2; exit 2 ;;
esac
STAMP="$(date +%Y%m%d-%H%M%S)"
for NAME in $LIST; do
  echo "=== [$STAGE] $NAME"
  if [[ "$STAGE" == smoke ]]; then
    "$HERE/scripts/sc_smoke.sh" "$NAME" "$NGPU" || echo "!!! FAILED: $NAME"
  else
    "$HERE/scripts/sc_run.sh" "$NAME" "$STAMP" || echo "!!! FAILED: $NAME"
  fi
done
