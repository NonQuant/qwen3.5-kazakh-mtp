#!/usr/bin/env bash
# Every baseline number: acceptance on all prompts first, then timing.
# Rerunning resumes from results/baselines_raw.csv.
set -u
cd "$(dirname "$0")/.."
bench=".venv/bin/python scripts/01_bench.py"
$bench --suites accept --configs base base-mtp2 kazakh kazakh-ngram2
$bench --suites accept --sampling default --configs base-mtp1 base-mtp3 kazakh-ngram1 kazakh-ngram3
$bench --suites speed --sampling default --configs base base-mtp2 kazakh kazakh-ngram2
