# Day 1 baselines (partial)

The files in `rtx3090/` were measured on an RTX 3090 (rage), vLLM 0.36.0, one pass per cell at concurrency 32 on all prompts
(kk 200, ru 100, en 100). Raw rows are in `rtx3090/baselines_raw.csv`, the summary in `rtx3090/baselines.csv`.

## Missing

- The whole `speed` suite (concurrency 1 / 4 / 16 / 32, 3 repeats). The "reruns agree within 5%" check has not been run.
- One cell: `kazakh-ngram3`, English, thinking on.
- Throughput in these CSVs is a single run at concurrency 32. Do not compare it with numbers from another GPU.

## Open before Day 2

With greedy sampling, few outputs are identical with and without speculation (0 to 11 per language and mode).
It is not known whether speculation or batching at concurrency 32 causes this. Run the same greedy
config twice at concurrency 1 to tell them apart before writing the exactness test.

## Next, on the next GPU

Copy the repo without `results/*.csv` (the runner skips cells already listed there), or pass `--out` a new folder:

```bash
.venv/bin/python scripts/01_bench.py --suites speed --sampling default --configs base base-mtp2 kazakh kazakh-ngram2 --out results/speed-5090
```
