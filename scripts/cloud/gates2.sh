#!/bin/bash
# Gate 1, second attempt, on the GPU machine. Run from /content/tt; first/last.pth is the first attempt's detector.
#   bash scripts/cloud/gates2.sh train [epochs] [batch]     data, training, and the pictures that choose (knoll, spatz, dev decks, real photos)
#   bash scripts/cloud/gates2.sh final                      the new test decks: open them once, and only when `train` met the marks
# After a lost machine: put the saved resume.pth in runs/s2 and give `train` again; it goes on after the last whole epoch.
# The rounds are scored by scripts/cloud/rounds.sh on a CPU machine. The rules are in results/MARKS.md.
set -euo pipefail
J=$(nproc); G="python scripts/tablegen"; TILES=${TILES:-24000}; TRAIN_DECKS=${DECKS:-160}
step() { echo "=== $(date +%H:%M:%S) $*"; }
views() {     # views NAME DECKS: whole tables at both scales
  for p in 2.13 1.60; do $G/compose.py tiles --decks "$2" --out "data/$1_$p" --n "${VIEWS:-200}" --split test --seed "$3" --full --ppm $p --jobs "$J"; done
}
score() {
  for p in 2.13 1.60; do
    python scripts/eval_detector.py --ckpt runs/s2/last.pth --data "data/$1_$p" --width 1920 --out "results/gates2/$1_ppm$p.json" || echo "=== $1 $p FAILED"
  done
}
case $1 in
train)
  step setup; bash scripts/cloud/get.sh > get.log 2>&1
  $G/decks.py --art art --out decks --train "$TRAIN_DECKS" --jobs "$J" | tail -1
  $G/decks.py --art art --out decks-dev --kind dev --jobs "$J" | tail -1
  mkdir -p decks-first && mv decks/knoll_* decks/spatz_* decks-first/
  step tiles; $G/compose.py tiles --decks decks --out data/tiles2 --n "$TILES" --seed 1000000 --split train --jobs "$J"
  views first decks-first 0; views dev decks-dev 300000
  step train; python scripts/train_detector.py --data data/tiles2 --weights first/last.pth --epochs "${2:-14}" --batch "${3:-32}" --workers "$J" --out runs/s2
  mkdir -p results/gates2; cp runs/s2/train.csv results/gates2/detector_train.csv
  step score; score first; score dev
  python scripts/eval_real_cards.py --ckpt runs/s2/last.pth --data real --size 853 640 --out results/gates2/real_853.json --sheet results/gates2/real_853.jpg || echo "=== real FAILED"
  python scripts/score_stock.py --ckpt runs/s2/last.pth --frames stock/frames --labels stock/labels_*.json --out results/gates2/stock_cards.json --sheet results/gates2/stock_cards.jpg || echo "=== stock missed"
  tar cf train2.tar runs/s2/last.pth results/gates2; step "TRAIN2 DONE" ;;
final)
  [ -e results/gates2/final_drawn_ppm2.13.json ] && { echo "already opened"; exit 1; }
  $G/decks.py --art art --out decks-new --kind test --jobs "$J" > /dev/null
  mkdir -p decks-drawn decks-published; mv decks-new/test_0* decks-drawn/; mv decks-new/test_1* decks-published/
  views final_drawn decks-drawn 600000; views final_published decks-published 700000
  score final_drawn; score final_published
  tar cf final2.tar results/gates2; step "FINAL2 DONE" ;;
esac
