#!/bin/bash
# gif.sh IN.mp4 OUT.gif [fps] [colors] [hqdn3d]: a README GIF, 800 px wide. The felt's fine noise is smoothed first and nothing is
# dithered, so still felt costs nothing. Needs ffmpeg.
set -euo pipefail
F=${FFMPEG:-ffmpeg}; fps=${3:-10}; colors=${4:-96}; noise=${5:-8:7:6:6}
"$F" -y -v error -i "$1" -filter_complex "fps=$fps,scale=800:-2:flags=lanczos,hqdn3d=$noise,split[a][b];[a]palettegen=max_colors=$colors:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" "$2"
