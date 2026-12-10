#!/usr/bin/env bash
# Reproduce one family of experiments; every run writes one JSON record to runs/.
# usage: bash scripts/reproduce.sh <family> [options of scripts/run_jobs.py, e.g. --workers 16 or --gpus 0,1]
set -euo pipefail
cd "$(dirname "$0")/.."
family="${1:-help}"
shift || true
FAMILIES="theory frame_design planted_head drifting_inputs drifting_rare_classes low_dim_heads word_embeddings cifar100_lt"
case "$family" in
  theory)
    mkdir -p runs/theory
    (cd experiments && python theory_checks.py ../runs/theory/theory_checks.json && python cost_bench.py ../runs/theory/cost_bench.json) ;;
  frame_design|planted_head|drifting_inputs|drifting_rare_classes|low_dim_heads|word_embeddings|cifar100_lt)
    python scripts/run_jobs.py "experiments/jobs/$family.txt" "$@" ;;
  all)
    for f in $FAMILIES; do bash scripts/reproduce.sh "$f" "$@"; done ;;
  *)
    echo "usage: bash scripts/reproduce.sh {${FAMILIES// /|}|all} [--workers N] [--gpus 0,1]"
    exit 1 ;;
esac
