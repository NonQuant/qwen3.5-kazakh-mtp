#!/usr/bin/env bash
# Rebuild the head from the two public models and measure everything again, into
# results/repro/ (or $OUT). Needs uv, an RTX 5090 with nothing else on it and
# about 60 GB of disk. It takes around a day and resumes if run again.
set -eu
cd "$(dirname "$0")/.."
python=.venv/bin/python
out=${OUT:-results/repro}

[ -x $python ] || uv venv --python 3.12 .venv
uv pip install --python $python --torch-backend=auto -r requirements.txt
export PATH="$PWD/.venv/bin:$PATH"
hf download Qwen/Qwen3.5-4B
hf download issai/Qwen3.5-4B-Kazakh
mkdir -p "$out"

# The head: copy it, generate training text, train one guess, then both.
[ -d checkpoints/kazakh-transplant ] || $python scripts/02_transplant.py
$python scripts/03_gen_data.py
if [ ! -d checkpoints/kazakh-mtp ]; then
    $python scripts/04_train_mtp.py --out checkpoints/head
    $python scripts/05_export.py --head checkpoints/head --out checkpoints/kazakh-mtp
fi
if [ ! -d checkpoints/kazakh-mtp-two ]; then
    $python scripts/04_train_mtp.py --init checkpoints/kazakh-mtp --second-weight 0.5 \
        --out checkpoints/head2
    $python scripts/05_export.py --head checkpoints/head2 --out checkpoints/kazakh-mtp-two
fi

# Acceptance of every config, then speed by users and on every prompt.
bench="$python scripts/01_bench.py"
two="kazakh-two-mtp1 kazakh-two-mtp2 kazakh-two-mtp3"
$bench --out "$out" --suites accept --sampling default
$bench --out "$out/users" --suites speed --sampling default --languages kk \
    --concurrency 4 16 32 64 --speed-prompts 200 200 200 200 --repeats 1 \
    --configs kazakh $two
$bench --out "$out/one-user" --suites speed --sampling default \
    --concurrency 1 --speed-prompts 200 --repeats 1 \
    --configs kazakh $two kazakh-mtp2 base base-mtp2

# Is the output the same, and as good.
EXACTNESS_MODEL=checkpoints/kazakh-mtp-two EXACTNESS_OUT="$(realpath "$out")/exactness.csv" \
    $python -m pytest -s tests/test_exactness.py
$python scripts/03_kazmmlu.py --spec kazakh-two-mtp2 --out "$out"
$python scripts/07_score.py --out "$out"

$python scripts/06_plots.py --results "$out" --out "$out"
echo "Done: $out/tables.md and $out/plots/"
