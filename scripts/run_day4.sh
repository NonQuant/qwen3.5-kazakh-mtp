#!/usr/bin/env bash
# Day 4 after training: export the head, then acceptance and timing, exactness,
# KazMMLU. Given the trainer's pid, it first waits for the trainer to exit.
# The variables below point it at another trained head.
set -u
cd "$(dirname "$0")/.."
python=.venv/bin/python
out=results/rtx5090
head=${HEAD_DIR:-checkpoints/head}
checkpoint=${CHECKPOINT:-checkpoints/kazakh-mtp}
config=${CONFIG:-kazakh-trained-mtp2}
checks=$out/${CHECKS:-day4}
if [ $# -gt 0 ]; then
    while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi
$python scripts/05_export.py --head $head --out $checkpoint || exit 1
bench="$python scripts/01_bench.py --out $out --configs $config"
$bench --suites accept
$bench --suites speed --sampling default
mkdir -p $checks
EXACTNESS_MODEL=$checkpoint EXACTNESS_OUT=$PWD/$checks/exactness.csv \
    $python -m pytest -s tests/test_exactness.py
$python scripts/03_kazmmlu.py --spec $config --out $checks
echo DAY4-END
