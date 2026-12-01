#!/bin/bash
# OCR the burned-in Mandarin subtitles of all downloaded 《百晓讲新闻》 episodes (Mac, Apple Vision), N workers sharing
# the work through 12_ocr_subtitles.py's lock files. Re-run while the download is still going: finished videos only
# (yt-dlp's intermediate `id.fNNN.mp4` files are skipped), episodes with cues are skipped.
#   bash wz_ocr.sh [workers]
set -u
cd "$(dirname "$0")"
V=$HOME/.OminiX/data/wz_video; O=$HOME/.OminiX/data/wz_subs; W=${1:-5}
mkdir -p "$O"
todo=$(find "$V" -maxdepth 1 -name "*.mp4" ! -name "*.f[0-9]*.mp4" | while read -r f; do
  id=$(basename "$f" .mp4); [ -f "$O/$id.cues.jsonl" ] || echo "$f"; done)
n=$(echo "$todo" | grep -c . || true)
echo "$(date '+%F %T') $n episodes to OCR with $W workers"
[ "$n" -eq 0 ] && exit 0
for k in $(seq 0 $((W - 1))); do
  # every worker sees the whole list (shuffled differently); the lock makes them split it
  echo "$todo" | sort -R | xargs python3 12_ocr_subtitles.py --out "$O" --fps 2 --band 0.16 --y_min 0.30 --scale 2 --min_conf 0.5 --left_max 0.35 --videos \
    > "$O/worker$k.log" 2>&1 &
done
wait
echo "$(date '+%F %T') done: $(ls "$O"/*.cues.jsonl | wc -l) cue files"
