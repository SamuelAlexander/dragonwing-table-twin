#!/bin/bash
# What a fresh Colab machine needs for the second attempt: packages, card art, fonts, YOLOX. Run from /content/tt.
set -euo pipefail
pip install -q resvg-py loguru pycocotools thop tabulate psutil opencv-python-headless 2>&1 | tail -1
mkdir -p art/arimo vendor data
for r in notpeter/Vector-Playing-Cards saulspatz/SVGCards masa-ottii/PlayingCardsSVG; do
  [ -d "art/${r/\//_}" ] || git clone -q --depth 1 "https://github.com/$r" "art/${r/\//_}"
done
if [ ! -d vendor/YOLOX ]; then
  git clone -q https://github.com/Megvii-BaseDetection/YOLOX vendor/YOLOX
  git -C vendor/YOLOX checkout -q 6ddff4824372906469a7fae2dc3206c7aa4bbaee
fi
[ -f art/arimo/Arimo.ttf ] || curl -sfL --retry 3 -o art/arimo/Arimo.ttf "https://raw.githubusercontent.com/google/fonts/main/ofl/arimo/Arimo%5Bwght%5D.ttf"
python scripts/tablegen/fonts.py --out art
echo GET DONE
