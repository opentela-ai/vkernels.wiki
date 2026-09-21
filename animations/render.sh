#!/usr/bin/env bash
# Render all wiki animations at 720p30 and flatten artifacts into animations/media/.
# Requires: manim on PATH (see README.md for the no-root install recipe).
set -euo pipefail
cd "$(dirname "$0")"

for scene in Roofline BankConflicts OccupancyVsPipelining FP8Dialects; do
    manim -qm scenes.py "$scene"
done

mkdir -p media
for f in media/videos/scenes/720p30/*.mp4; do
    base="$(basename "$f" .mp4)"
    cp "$f" "media/${base}.mp4"
    # poster = last frame, for static markdown embedding
    ffmpeg -y -loglevel error -sseof -0.1 -i "media/${base}.mp4" -frames:v 1 "media/${base}.png"
done
echo "done:"; ls -la media/*.mp4 media/*.png
