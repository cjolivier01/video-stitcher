#!/usr/bin/env bash
# Stitch the CAHA Golden Bears recording with the release reco CLI.
#
# Usage:
#   ./scripts/stitch-caha-golden-bears.sh
#   OUTPUT=/path/to/panorama.mp4 ./scripts/stitch-caha-golden-bears.sh
#   RECALIBRATE=1 ./scripts/stitch-caha-golden-bears.sh
#   MAX_FRAMES=60 ./scripts/stitch-caha-golden-bears.sh

set -euo pipefail

readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly GAME_DIR="${GAME_DIR:-$HOME/Videos/caha-golden-bears}"
readonly STATE_DIR="$GAME_DIR/reco"
# The suffix ties the calibration artifact to the measured one-frame sync.
# It avoids reusing the earlier calibration file made with a different offset.
readonly CALIBRATION="$STATE_DIR/caha-golden-bears-match-sync-minus-1.json"
readonly OUTPUT_TEMPLATE="${OUTPUT:-$GAME_DIR/caha-golden-bears-reco-4k.mp4}"
# Hockeymon reports frames. The same sound lands ~17.6 ms later in the left
# file, so skip one left frame at 60000/1001 fps.
readonly SYNC_OFFSET=-1

left=(
    "$GAME_DIR/GX010107.MP4" "$GAME_DIR/GX020107.MP4"
    "$GAME_DIR/GX030107.MP4" "$GAME_DIR/GX040107.MP4"
    "$GAME_DIR/GX050107.MP4" "$GAME_DIR/GX060107.MP4"
    "$GAME_DIR/GX070107.MP4"
)
right=(
    "$GAME_DIR/GX010106.MP4" "$GAME_DIR/GX020106.MP4"
    "$GAME_DIR/GX030106.MP4" "$GAME_DIR/GX040106.MP4"
    "$GAME_DIR/GX050106.MP4" "$GAME_DIR/GX060106.MP4"
    "$GAME_DIR/GX070106.MP4"
)

if [[ ! -d "$GAME_DIR" ]]; then
    echo "Game directory does not exist: $GAME_DIR" >&2
    exit 1
fi

for video in "${left[@]}" "${right[@]}"; do
    if [[ ! -f "$video" ]]; then
        echo "Required game chapter does not exist: $video" >&2
        exit 1
    fi
done

readonly OUTPUT_DIR="$(dirname "$OUTPUT_TEMPLATE")"
readonly OUTPUT_NAME="$(basename "$OUTPUT_TEMPLATE")"
if [[ ! -d "$OUTPUT_DIR" ]]; then
    echo "Output directory does not exist: $OUTPUT_DIR" >&2
    exit 1
fi

# Insert the run number before the requested output extension.
if [[ "$OUTPUT_NAME" == *.* && "$OUTPUT_NAME" != .* ]]; then
    readonly OUTPUT_STEM="${OUTPUT_NAME%.*}"
    readonly OUTPUT_EXTENSION=".${OUTPUT_NAME##*.}"
else
    readonly OUTPUT_STEM="$OUTPUT_NAME"
    readonly OUTPUT_EXTENSION=""
fi

mkdir -p "$STATE_DIR"

readonly RECO="$REPO_ROOT/target/release/reco"
make -C "$REPO_ROOT" cargo ARGS='build --release -p reco-cli --features gstreamer'

if [[ ! -x "$RECO" ]]; then
    echo "Release reco binary was not produced: $RECO" >&2
    exit 1
fi

if [[ "${RECALIBRATE:-0}" == "1" || ! -f "$CALIBRATION" ]]; then
    echo "Calibrating the first camera pair..."
    "$RECO" calibrate "${left[0]}" "${right[0]}" \
        --frames 4 \
        --auto-sync false \
        --sync-offset "$SYNC_OFFSET" \
        --skip-start 270 \
        --output "$CALIBRATION"
else
    echo "Reusing calibration: $CALIBRATION"
fi

# reco accepts semicolon-delimited paths as one chained input.  Do not quote
# this value at the call site as separate arguments: it must remain one input.
left_input=$(IFS=';'; printf '%s' "${left[*]}")
right_input=$(IFS=';'; printf '%s' "${right[*]}")

extra_args=()
if [[ -n ${MAX_FRAMES:-} ]]; then
    [[ $MAX_FRAMES =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_FRAMES must be positive' >&2; exit 1; }
    extra_args+=(--max-frames "$MAX_FRAMES")
fi

# Share a sequence with every numbered file, including other renderers' files
# and sidecars. Reserve the name before the encoder starts producing packets.
OUTPUT=$(python3 - "$OUTPUT_DIR" "$OUTPUT_STEM" "$OUTPUT_EXTENSION" <<'PY'
import fcntl
import os
from pathlib import Path
import re
import sys

directory, stem, extension = sys.argv[1:]
suffix = re.compile(r".*-([0-9]+)(?:\.[^.]+)*", re.DOTALL)
fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
try:
    fcntl.flock(fd, fcntl.LOCK_EX)
    with os.scandir(directory) as entries:
        highest = max((int(match[1]) for entry in entries if entry.is_file()
                       and (match := suffix.fullmatch(entry.name))), default=0)
    output = Path(directory) / f"{stem}-{highest + 1}{extension}"
    output.touch(exist_ok=False)
    print(output)
finally:
    os.close(fd)
PY
)
readonly OUTPUT

echo "Stitching all seven chapter pairs to: $OUTPUT"
"$RECO" stitch "$left_input" "$right_input" \
    --calibration "$CALIBRATION" \
    --sync-offset "$SYNC_OFFSET" \
    --width 3840 --height 2160 \
    --codec hevc --quality high \
    --jetson "${extra_args[@]}" \
    --output "$OUTPUT"
