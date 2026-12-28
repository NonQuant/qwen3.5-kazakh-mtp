# Day 1 baselines

The baseline set is in `rtx5090/`: RTX 5090, vLLM 0.36.0, `baselines.csv` (summary) and `baselines_raw.csv` (every run).
`rtx3090/` holds an earlier partial run on another GPU. Do not mix speed numbers from the two.

Two suites:

- `accept`: every prompt once (kk 200, ru 100, en 100) at concurrency 32. Use it for acceptance. Greedy was run for the
  four main configs only.
- `speed`: concurrency 1 / 4 / 16 / 32 with 8 / 16 / 32 / 64 prompts, 3 repeats, default sampling, for
  `base`, `base-mtp2`, `kazakh`, `kazakh-ngram2`.

## Mean acceptance length, default sampling (thinking off / on)

| config | kk | ru | en |
|---|---|---|---|
| base-mtp1 | 1.60 / 1.70 | 1.63 / 1.70 | 1.69 / 1.72 |
| base-mtp2 | 1.91 / 2.14 | 1.98 / 2.15 | 2.08 / 2.18 |
| base-mtp3 | 2.03 / 2.41 | 2.15 / 2.42 | 2.33 / 2.46 |
| kazakh-ngram1 | 1.05 / 1.12 | 1.05 / 1.11 | 1.04 / 1.11 |
| kazakh-ngram2 | 1.08 / 1.17 | 1.06 / 1.16 | 1.05 / 1.14 |
| kazakh-ngram3 | 1.08 / 1.19 | 1.07 / 1.18 | 1.06 / 1.16 |

## Single-user speed-up from speculation with 2 draft tokens (thinking off / on)

| pair | kk | ru | en |
|---|---|---|---|
| base-mtp2 over base | 1.28 / 1.45 | 1.37 / 1.43 | 1.46 / 1.46 |
| kazakh-ngram2 over kazakh | 1.00 / 1.09 | 0.98 / 1.04 | 0.94 / 1.05 |

## Reruns within 5%

94 of 96 speed cells are within 5%. The other two were `kazakh` kk thinking on (8.1%) and `base-mtp2` ru thinking off
(5.04%), both at concurrency 4 with 16 prompts. Re-timed with 64 prompts they agree within 2.1% and 0.25% (`rtx5090/rerun/`).

With so few prompts, throughput above concurrency 1 includes the time the batch spends draining, and it rises with
more prompts. Compare throughput only between cells with the same `requests` value. The rerun rows are kept separate
for that reason.

## Greedy outputs are not identical

`rtx5090/greedy_check.csv`, 60 prompts, thinking off, 256 tokens:

- The same config rerun one request at a time: 60/60 identical.
- Batched 32 at a time against one at a time: 9 to 21 of 60 identical.
- Speculation against none, one at a time: 15/60 (MTP), 8/60 (n-gram).

`rtx5090/greedy_divergence.csv` records the first differing token of each pair. There the two best candidates are at
most 0.25 apart in logprob (median 0.125, against 2.4 to 2.9 over all tokens). So outputs split at near ties, which
points to numerical noise and not to a wrong model state.

Two attempted fixes (vLLM 0.36.0, on the Z890):

- `--dtype float32`: the server does not start. The fused norm kernel for this model accepts 16-bit only.
- `VLLM_BATCH_INVARIANT=1`: without speculation, `base` batched matched one at a time on 60/60 (21/60 before).
  With speculation the server refuses to start: it "does not support speculative decoding or ReplaySSM with
  GDN_ATTN layers". So the plan's "100% token-identical with and without MTP" cannot be met in this vLLM version.

## Not measured

- Greedy sampling in the `speed` suite, and for 1 and 3 draft tokens.
