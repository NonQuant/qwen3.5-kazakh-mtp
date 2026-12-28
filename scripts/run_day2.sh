#!/usr/bin/env bash
# Day 2 on the transplanted head: acceptance and timing, exactness, KazMMLU.
# Run 02_transplant.py first. The benchmark resumes if rerun.
set -u
cd "$(dirname "$0")/.."
python=.venv/bin/python
out=results/rtx5090
bench="$python scripts/01_bench.py --out $out --configs kazakh-mtp2"
$bench --suites accept
$bench --suites speed --sampling default
EXACTNESS_MODEL=checkpoints/kazakh-transplant EXACTNESS_OUT=$PWD/$out/exactness.csv \
    $python -m pytest -s tests/test_exactness.py
$python scripts/03_kazmmlu.py --out $out
echo DAY2-END
