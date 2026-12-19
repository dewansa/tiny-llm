#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python verify.py
python analyze.py
python pairs.py main controls patch scale
python challenge_stats.py
python follow_stats.py
python extra_stats.py
python local_stats.py
python competition_stats.py
python plots.py
