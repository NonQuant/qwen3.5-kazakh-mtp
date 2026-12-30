#!/usr/bin/env bash
# Day 5 ablations on the released head: 1, 2 and 3 draft tokens, more users,
# and one-user timing on every prompt. Rerunning resumes where it stopped.
set -u
cd "$(dirname "$0")/.."
bench=".venv/bin/python scripts/01_bench.py"
out=results/rtx5090
two="kazakh-two-mtp1 kazakh-two-mtp2 kazakh-two-mtp3"
$bench --out $out --suites accept --sampling default --configs kazakh-two-mtp3
# Kazakh throughput by number of users, all 200 prompts in every cell.
$bench --out $out/users --suites speed --sampling default --languages kk \
    --concurrency 4 16 32 64 --speed-prompts 200 200 200 200 --repeats 1 \
    --configs kazakh $two
# One user on every prompt. A few prompts are too noisy for a 1.3x target.
$bench --out $out/one-user --suites speed --sampling default \
    --concurrency 1 --speed-prompts 200 --repeats 1 \
    --configs kazakh $two kazakh-mtp2 base base-mtp2
echo DAY5-END
