#!/usr/bin/env bash
# Day 4 after training: export the head, then acceptance and timing, exactness,
# KazMMLU. Given the trainer's pid, it first waits for the trainer to exit.
set -u
cd "$(dirname "$0")/.."
python=.venv/bin/python
out=results/rtx5090
if [ $# -gt 0 ]; then
    while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi
$python scripts/05_export.py || exit 1
bench="$python scripts/01_bench.py --out $out --configs kazakh-trained-mtp2"
$bench --suites accept
$bench --suites speed --sampling default
mkdir -p $out/day4
EXACTNESS_MODEL=checkpoints/kazakh-mtp EXACTNESS_OUT=$PWD/$out/day4/exactness.csv \
    $python -m pytest -s tests/test_exactness.py
$python scripts/03_kazmmlu.py --spec kazakh-trained-mtp2 --out $out/day4
echo DAY4-END
