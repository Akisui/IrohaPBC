#!/bin/bash
# One setting from scratch: every arm for a dataset, a protocol and a matcher.
#   bash scripts/reproduce.sh pbc_real kall dacon_v1_1    # X, X + PeCA, X + Iroha
#   bash scripts/reproduce.sh pbc_real kall none          # Iroha-Aoba, Iroha-Momiji (and their direct matching)
# Steps that are already done are skipped (features and views are computed once per dataset).
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET=${1:?dataset (a name in datasets.json)}; PROTOCOL=${2:?protocol: k1 | k2 | kall | adj}; MATCHER=${3:?matcher}
WORK=${IROHA_WORK:-work}
case "$PROTOCOL" in k1|k2|kall|adj) ;; *) echo "unknown protocol '$PROTOCOL': choose k1, k2, kall or adj" >&2; exit 2 ;; esac

case "$MATCHER" in
none)
  # Our region matchers: only the DINOv3 views are needed (computed once per dataset).
  python scripts/extract_views.py --dataset "$DATASET" --views global local ft ;;
dacon_v1_0)
  # DACoN v1.0 runs from its own repository; row X of run_iroha.py is DACoN matched by its own features.
  python baselines/dacon/export_features.py --dataset "$DATASET" --version 1_0 ;;
basicpbc)
  # BasicPBC runs from its own repository; row X of run_iroha.py is BasicPBC's own answer.
  python baselines/basicpbc/export_assignments.py --dataset "$DATASET" --protocol "$PROTOCOL" ;;
*)
  # The matcher alone and the matcher + PeCA, with PeCA's code; the first run also exports the features X.
  PECA_DATASET=$DATASET; PECA_PROTOCOL=$PROTOCOL
  if [ "$PROTOCOL" = adj ]; then
    # X of every frame comes from a run on the original dataset; PeCA itself runs on three-frame scenes.
    [ -e "$WORK/peca_runs/$DATASET/k2/$MATCHER/matcher/done" ] || python baselines/peca/run_peca.py --dataset "$DATASET" --protocol k2 --matcher "$MATCHER" --method matcher
    python baselines/peca/make_adj_dataset.py --dataset "$DATASET"
    PECA_DATASET=${DATASET}_adj; PECA_PROTOCOL=ends
  fi
  for METHOD in matcher peca; do
    ARM=$([ "$METHOD" = peca ] && echo PeCA || echo matcher)
    [ -e "$WORK/peca_runs/$PECA_DATASET/$PECA_PROTOCOL/$MATCHER/$ARM/done" ] || python baselines/peca/run_peca.py --dataset "$PECA_DATASET" --protocol "$PECA_PROTOCOL" --matcher "$MATCHER" --method "$METHOD"
  done ;;
esac

python scripts/run_iroha.py --dataset "$DATASET" --protocol "$PROTOCOL" --matcher "$MATCHER"
python scripts/evaluate.py --dataset "$DATASET" --protocol "$PROTOCOL" --matcher "$MATCHER"
[ "$PROTOCOL" = adj ] && [ -n "${PECA_DATASET:-}" ] && python scripts/evaluate.py --dataset "$PECA_DATASET" --protocol ends --matcher "$MATCHER"
exit 0
