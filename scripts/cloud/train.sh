#!/bin/bash
# Train both networks and score them, on the data setup.sh made. Run from /content/tt.
#   bash scripts/cloud/train.sh [epochs] [batch]
# The small stack reader goes first (minutes); then the detector and its tests.
set -euo pipefail
EPOCHS=${1:-12}; BATCH=${2:-32}
mkdir -p runs results/gates
python scripts/stack_net.py train --train data/st_train.npz --val data/st_val.npz --epochs 25 --out runs/stack | tee results/gates/stack_train.log
python scripts/stack_net.py test --ckpt runs/stack/last.pth --npz data/st_test_*.npz --out results/gates/gate3_stacks_generated.json \
  || echo '=== Gate 3 test FAILED'
python scripts/train_detector.py --data data/tiles --weights yolox_s.pth --epochs "$EPOCHS" --batch "$BATCH" \
  --workers "$(nproc)" --out runs/s | tee results/gates/detector_train.log
cp runs/s/train.csv results/gates/detector_train.csv
for p in 2.13 1.60; do
  for w in 1920 1280; do
    python scripts/eval_detector.py --ckpt runs/s/last.pth --data data/full_$p --width $w \
      --out results/gates/gate1_generated_ppm${p}_w$w.json || echo "=== Gate 1 test ppm $p width $w FAILED"
  done
done
if [ -d real ]; then
  for s in "853 640" "1280 960"; do
    # shellcheck disable=SC2086
    python scripts/eval_real_cards.py --ckpt runs/s/last.pth --data real --size $s \
      --out "results/gates/gate1_real_${s% *}.json" --sheet "results/gates/gate1_real_${s% *}.jpg" \
      || echo "=== real-photo test $s FAILED"
  done
fi
echo TRAIN DONE
