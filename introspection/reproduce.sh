#!/usr/bin/env bash
# On one 80 GB CUDA device, in a fresh copy of the source.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw
python pilot.py
python calibrate.py pilot
python develop.py
python calibrate.py test
python confirm.py validation replicate main controls source patch
python challenge.py
python scale.py 32
python followup.py
python cache_cut.py screen
python scale_diagnose.py
python localize.py
python competition.py
