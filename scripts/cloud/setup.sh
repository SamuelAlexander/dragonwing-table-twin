#!/bin/bash
# Prepare a Colab VM (or any Linux GPU box) and generate all the data. Run from /content/tt.
#   bash scripts/cloud/setup.sh [train_tiles] [train_stacks]
set -euo pipefail
TILES=${1:-16000}; STACKS=${2:-60000}; J=$(nproc)
pip install -q resvg-py loguru pycocotools thop tabulate psutil opencv-python-headless 2>&1 | tail -1
mkdir -p art/fonts art/arimo data vendor
[ -d art/notpeter_Vector-Playing-Cards ] || git clone -q --depth 1 https://github.com/notpeter/Vector-Playing-Cards art/notpeter_Vector-Playing-Cards &
[ -d art/saulspatz_SVGCards ] || git clone -q --depth 1 https://github.com/saulspatz/SVGCards art/saulspatz_SVGCards &
if [ ! -d vendor/YOLOX ]; then
  (git clone -q https://github.com/Megvii-BaseDetection/YOLOX vendor/YOLOX && git -C vendor/YOLOX checkout -q 6ddff4824372906469a7fae2dc3206c7aa4bbaee) &
fi
[ -f yolox_s.pth ] || curl -sfL -o yolox_s.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth &
F=https://raw.githubusercontent.com/google/fonts/main
[ -f art/arimo/Arimo.ttf ] || curl -sfL --retry 3 -o art/arimo/Arimo.ttf "$F/ofl/arimo/Arimo%5Bwght%5D.ttf" &
for p in ofl/bebasneue/BebasNeue-Regular ofl/anton/Anton-Regular ofl/arvo/Arvo-Bold ofl/abrilfatface/AbrilFatface-Regular \
  ofl/ptserif/PT_Serif-Web-Bold ofl/crimsontext/CrimsonText-Bold ofl/oswald/Oswald%5Bwght%5D ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D \
  apache/robotoslab/RobotoSlab%5Bwght%5D ofl/archivonarrow/ArchivoNarrow%5Bwght%5D ofl/bitter/Bitter%5Bwght%5D; do
  n=$(basename "$p"); n=${n%%%5B*}; [ -f "art/fonts/$n.ttf" ] || curl -sfL --retry 3 -o "art/fonts/$n.ttf" "$F/$p.ttf" &
done
wait
ls art/fonts | wc -l
G="python scripts/tablegen"
$G/decks.py --art art --out decks --train 60 --jobs "$J" | tail -1
date
$G/compose.py tiles --decks decks --out data/tiles --n "$TILES" --split train --jobs "$J"
for p in 2.13 1.60; do $G/compose.py tiles --decks decks --out data/full_$p --n 200 --split test --full --ppm $p --jobs "$J"; done
$G/compose.py tiles --decks decks --out data/calib --n 60 --seed 7000000 --split train --full --ppm 2.13 --jobs "$J"   # for the w8a8 export
date
$G/compose.py stacks --decks decks --out data/st_train.npz --n "$STACKS" --split train --jobs "$J"
$G/compose.py stacks --decks decks --out data/st_val.npz --n 4000 --seed 5000000 --split train --jobs "$J"
for e in 5 10 15 20 30 40 60; do $G/compose.py stacks --decks decks --out data/st_test_elev$e.npz --n 2000 --split test --elev $e --ppm 2.05 --jobs "$J"; done
for p in 1.4 3.0; do $G/compose.py stacks --decks decks --out data/st_test_ppm$p.npz --n 2000 --split test --elev 10 --ppm $p --jobs "$J"; done
date
echo SETUP DONE
