#!/bin/bash
# The 60 rendered rounds of the second attempt, on a CPU machine. Run from /content/tt.
#   bash scripts/cloud/rounds.sh film            film them (about 40 min on 8 cores); nobody opens them before the scoring
#   bash scripts/cloud/rounds.sh score COMMIT    (about 11 h on 8 cores; after a lost machine put dump2 back and give it again) detector runs/s/last.pth and stack reader runs/stack/last.pth, then the ledger
# Fixed on 24 Dec 2026, before the second training run, and the same as the first time: at least 80 % of cheats caught, the rewind
# within 0.2 s for at least 90 % of those, at most 3 false alerts in 30 honest rounds. Nothing is tuned on these rounds.
# After training, the blank-middle test of results/diagnosis/gate1_causes.json is repeated on the same tables, as a diagnosis without a mark.
set -euo pipefail
J=$(nproc); SEED=${SEED:-6000}; N=${ROUNDS:-30}
case $1 in
film)
  bash scripts/cloud/get.sh > get.log 2>&1
  python scripts/tablegen/decks.py --art art --out decks-new --kind test --jobs "$J" > /dev/null
  python scripts/tablegen/film.py set --decks decks-new --out rounds/test2 --n "$N" --seed "$SEED" --jobs "$J" ;;
score)
  mkdir -p results/gates2
  OMP_NUM_THREADS=2 python scripts/score_rounds.py --go-on --rounds rounds/test2 --models runs --hands found --jobs "${JOBS:-4}" --commit "$2" --dump dump2 --out results/gates2/rounds_hands_found.json || echo "=== a mark was missed"
  python scripts/score_rounds.py --from-dump dump2 --hands truth --commit "$2" --out results/gates2/rounds_hands_truth.json || echo "=== a mark was missed"
  tar cf rounds2.tar results/gates2 dump2; echo "=== ROUNDS2 DONE" ;;
esac
