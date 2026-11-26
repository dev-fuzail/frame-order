#!/usr/bin/env bash
# Builds a small local benchmark from videos on this machine into $1 (default ~/ftest).
set -e
D=${1:-$HOME/ftest}
P=$HOME/mnt/claude-projects
T=$(dirname "$0")/make_testdata.py
mkdir -p "$D"
python3 "$T" "$P/arabic-to-roman-urdu-subtitles/input/1.mp4" "$D/talk"   30 20 10 480 1
python3 "$T" "$P"/clipping-saas/output/2934045907/clips/01_*.mp4 "$D/game"   5 30 10 270 2
python3 "$T" "$P"/clipping-saas/output/live-caseoh-1120-040245/clips/01_*.mp4 "$D/caseoh" 0 16 12 270 3
python3 "$T" "$P/arabic-to-roman-urdu-subtitles/input/2.mp4" "$D/long"   20 60 5 400 4
python3 "$T" "$P"/clipping-saas/output/2934513082/clips/02_*.mp4 "$D/game30fps" 10 10 30 270 5
