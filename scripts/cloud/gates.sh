#!/bin/bash
# Everything one GPU session has to do, in the order that wastes the least of it. Run from /content/tt.
#   bash scripts/cloud/gates.sh COMMIT [epochs] [batch]
# stock/ holds the real stock frames and their blind labels; pair1/ the generated pair (scripts/app/pair_clip.py).
# The 60 test rounds (seed 5000 on) are filmed here and first opened by the scoring run at the end. A dry run sets SEED=4000.
set -euo pipefail
COMMIT=$1; EPOCHS=${2:-12}; BATCH=${3:-32}; N=${ROUNDS:-30}; SEED=${SEED:-5000}; TRAIN_TILES=${TILES:-16000}; TRAIN_STACKS=${STACKS:-60000}
step() { echo "=== $(date +%H:%M:%S) $*"; }
failed=()                                               # a scorer that stops must not cost the other results
try() { local name=$1; shift; step "$name"; "$@" || { failed+=("$name"); echo "=== $name: stopped, or missed a mark"; }; }
step data; bash scripts/cloud/setup.sh "$TRAIN_TILES" "$TRAIN_STACKS" > setup.log 2>&1
step "films, beside the training"
nice python scripts/tablegen/film.py set --decks decks --out rounds/test --n "$N" --seed "$SEED" --jobs "${FILM_JOBS:-5}" > film.log 2>&1 &
films=$!
step train; bash scripts/cloud/train.sh "$EPOCHS" "$BATCH"
try stock python scripts/score_stock.py --ckpt runs/s/last.pth --frames stock/frames --labels stock/labels_*.json \
  --out results/gates/stock_cards.json --sheet results/gates/stock_cards.jpg
try pair python scripts/score_pair.py --clip pair1 --models runs --out results/gates/generated_pair.json
step "wait for the films"; wait $films || { failed+=(films); echo "=== films FAILED"; }; tail -1 film.log
try "rounds, hands found" python scripts/score_rounds.py --rounds rounds/test --models runs --hands found --jobs 2 --commit "$COMMIT" \
  --dump dump --out results/gates/rounds_hands_found.json
try "rounds, hands known" python scripts/score_rounds.py --from-dump dump --hands truth --commit "$COMMIT" --out results/gates/rounds_hands_truth.json
tar cf results.tar runs/s/last.pth runs/stack/last.pth results $([ -d dump ] && echo dump)
step "GATES DONE, stopped or missed a mark: ${failed[*]:-none}"
