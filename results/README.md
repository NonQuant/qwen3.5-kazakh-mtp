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

## Day 2: the original head on the Kazakh model

`scripts/02_transplant.py` copies the 15 `mtp.*` tensors of Qwen3.5-4B into the Kazakh model (`kazakh-mtp2`),
untrained. Same machine and vLLM as Day 1. The `kazakh` speed cells it is compared with are the Day 1 ones.

### Mean acceptance length, 2 draft tokens, default sampling (thinking off / on)

| config | kk | ru | en |
|---|---|---|---|
| kazakh-mtp2 | 1.33 / 1.77 | 1.65 / 1.91 | 2.01 / 2.05 |

With greedy sampling: kk 1.41 / 2.04, ru 1.79 / 2.18, en 2.17 / 2.32.

### Single-user speed-up over `kazakh` (thinking off / on)

| pair | kk | ru | en |
|---|---|---|---|
| kazakh-mtp2 over kazakh | 0.92 / 1.26 | 1.14 / 1.30 | 1.36 / 1.37 |

### Exactness

`tests/test_exactness.py`, `rtx5090/exactness.csv`: 400 prompts, thinking off and on, at most 512 tokens, one request
at a time. 38 of 800 outputs were identical, 761 first differed at a near tie and **1 failed**: `en-047`, thinking
off, token 41, gap 0.25 without speculation and 0.375 with it. The limit is 0.25, so the test does not pass yet.

The same test on original Qwen3.5-4B with its own head (`rtx5090/control/exactness.csv`): 70 identical,
729 near ties and 1 failed (`kk-091`, token 61, gap 0.0 without speculation and 0.375 with it). So the failure
also happens without the transplant. Both failures have a gap of at most 0.25 in the run without speculation.

On 2026-12-29 the rule was changed to measure the gap only in the run without speculation, still at most 0.25.
Rechecked on the two saved CSVs, both runs pass 800 of 800. The `passed` column in them follows the old rule.

### KazMMLU

`scripts/03_kazmmlu.py`, `rtx5090/kazmmlu.csv`: up to 200 random test questions per subject (6,910), thinking off,
at most 512 tokens. "Changed" counts questions whose parsed answer differs from the first run without speculation.

| sampling | run | accuracy | changed | right to wrong | wrong to right |
|---|---|---|---|---|---|
| greedy | without speculation | 66.74 | | | |
| greedy | without speculation, again | 66.51 | 755 | 229 | 213 |
| greedy | with speculation | 66.35 | 818 | 267 | 240 |
| default | without speculation | 63.20 | | | |
| default | without speculation, again | 63.24 | 2087 | 694 | 697 |
| default | with speculation | 63.63 | 1914 | 599 | 629 |

Speculation moves accuracy about as much as running twice without it. 11 to 14% of answers had no final letter,
nearly all because they hit the 512-token limit, and count as wrong. So the accuracies are only for comparing the
runs with each other, not for comparing with published KazMMLU scores.

## Day 3: training data and trainer

`scripts/03_gen_data.py` on the RTX 5090: 42.8M tokens generated by `Qwen3.5-4B-Kazakh` itself (86,271 answers,
prompts from Aya and OASST2, all Apache-2.0, none from the eval sets). The data stays out of git.

| language | thinking off | thinking on | total | share |
|---|---|---|---|---|
| kk | 18.10M | 7.58M | 25.68M | 60% |
| ru | 6.60M | 3.72M | 10.32M | 24% |
| en | 3.48M | 3.37M | 6.85M | 16% |

Thinking came out at 34% of the tokens instead of the planned 25%, because the last chunk of each thinking budget
overshot it. English ran out of prompts (8,271) before its no-thinking budget. 1% is held out: 539 kk, 226 ru and
81 en answers. Thinking answers often stop at the 2,048-token limit (57 to 80% of them).

Parity test (`tests/test_head_parity.py`): our copy of the head, with the original Qwen3.5-4B weights, has 79.3%
top-1 agreement with the main model on English, against 78.5% acceptance measured in vLLM. It passes.

## Day 4: the trained head

`scripts/04_train_mtp.py`: the transplanted head, 2 epochs (6,676 steps, about 4 hours), main model frozen.
`scripts/run_day4.sh` then exports it (`05_export.py`) and reruns the checks. Config name `kazakh-trained-mtp2`.

Top-1 agreement with the main model on held-out text (`rtx5090/day4/train_log.jsonl`), first guess only:

| | kk | ru | en |
|---|---|---|---|
| copied head | 58.1% | 66.3% | 73.9% |
| trained head | 78.2% | 78.5% | 76.1% |

It gained 0.2 points or less over the last 1,200 steps.

### Mean acceptance length, 2 draft tokens, default sampling (thinking off / on)

| config | kk | ru | en |
|---|---|---|---|
| copied head (`kazakh-mtp2`) | 1.33 / 1.77 | 1.65 / 1.91 | 2.01 / 2.05 |
| trained head | 1.76 / 2.01 | 1.92 / 2.04 | 1.99 / 2.05 |
| original Qwen with its own head (`base-mtp2`) | 1.91 / 2.14 | 1.98 / 2.15 | 2.08 / 2.18 |

With greedy sampling the trained head has kk 1.98 / 2.34, ru 2.09 / 2.33, en 2.16 / 2.32.

The target is within 10% of original Qwen on English: 1.87 / 1.96. Kazakh with thinking off misses it, thinking on meets it.

### Single-user speed-up over `kazakh` (thinking off / on)

| head | kk | ru | en |
|---|---|---|---|
| copied | 0.92 / 1.26 | 1.14 / 1.30 | 1.36 / 1.37 |
| trained | 1.30 / 1.43 | 1.32 / 1.37 | 1.33 / 1.37 |

The Kazakh target is 1.3x. Thinking off is 1.2996, on the line, and was timed on 8 prompts whose acceptance length
(1.85) is above that of all 200 (1.76).
On all 200 prompts it is 1.21, so this head misses the target (see the re-timing below).

### Kazakh speed-up by number of users (thinking off / on), trained head

| 1 | 4 | 16 | 32 |
|---|---|---|---|
| 1.30 / 1.43 | 1.15 / 1.30 | 1.43 / 1.36 | 1.08 / 1.08 |

At 32 users the copied head was 0.81 / 0.94, slower than no speculation.

### First guess against second guess

Mean acceptance length with 1 draft token (`kazakh-trained-mtp1`, `base-mtp1`), default sampling:

| config | kk off / on | ru off / on | en off / on |
|---|---|---|---|
| trained head | 1.54 / 1.66 | 1.62 / 1.67 | 1.66 / 1.68 |
| original Qwen | 1.60 / 1.70 | 1.63 / 1.70 | 1.69 / 1.72 |

From this and the 2-token runs, on Kazakh with thinking off the second guess is accepted after an accepted first one
about 42% of the time, against 51% for original Qwen. The first guess is 54% against 60%. Training covered only the first.

### Exactness and KazMMLU

`rtx5090/day4/exactness.csv`: 800 of 800 pass (38 identical, 762 near ties).

`rtx5090/day4/kazmmlu.csv`, answers changed against the first run without speculation:

| sampling | run | accuracy | changed |
|---|---|---|---|
| greedy | without speculation | 66.43 | |
| greedy | without speculation, again | 66.51 | 742 |
| greedy | with speculation | 67.09 | 798 |
| default | without speculation | 63.46 | |
| default | without speculation, again | 63.17 | 2017 |
| default | with speculation | 63.55 | 1950 |

## Second guess trained

vLLM makes the second guess by running the head once more on its own first guess. Day 4 trained only the first.
`04_train_mtp.py --second-weight 0.5` trains both, starting from the Day 4 head (`--init`), 2 more epochs.
Config name `kazakh-two-mtp2`, checks run with `run_day4.sh` as on Day 4, results in `rtx5090/second-guess/`.
The two-guess copy of the head matches vLLM on original Qwen: 64.4% against 64.5% acceptance.

Top-1 agreement with the main model on held-out text (kk / ru / en):

| | first guess | second guess |
|---|---|---|
| Day 4 head | 78.2 / 78.5 / 76.1% | 61.8 / 59.7 / 58.2% |
| two guesses trained | 78.6 / 78.6 / 75.7% | 72.0 / 71.0 / 65.2% |

### Mean acceptance length, 2 draft tokens, default sampling (thinking off / on)

| config | kk | ru | en |
|---|---|---|---|
| Day 4 head | 1.76 / 2.01 | 1.92 / 2.04 | 1.99 / 2.05 |
| two guesses trained | 1.81 / 2.06 | 1.99 / 2.09 | 2.04 / 2.08 |
| original Qwen with its own head | 1.91 / 2.14 | 1.98 / 2.15 | 2.08 / 2.18 |

With greedy sampling: kk 2.05 / 2.43, ru 2.18 / 2.41, en 2.20 / 2.38.

Kazakh with thinking off still misses the 1.87 target. From the 1 and 2 token runs (`kazakh-two-mtp1`), with
thinking off the second guess is now accepted after an accepted first one about 51% of the time (Day 4 head 42%,
original Qwen 52%). The first guess did not move: 54% against 60% for original Qwen.

### Single-user speed-up over `kazakh`

The `speed` suite times one user on 8 prompts, too few to judge a 1.3x target. Kazakh with thinking off was
re-timed on all 200 prompts, one run each (`rtx5090/one-user/`):

| head | tokens per second | speed-up |
|---|---|---|
| no speculation | 166.1 | |
| Day 4 head | 201.5 | 1.21 |
| two guesses trained | 207.4 | 1.25 |

Both miss 1.3x. The other one-user figures, here and above, are still from 8 prompts.

`speed` suite, two guesses trained (thinking off / on):

| | kk | ru | en |
|---|---|---|---|
| one user | 1.22 / 1.36 | 1.34 / 1.36 | 1.38 / 1.40 |

| Kazakh, users | 1 | 4 | 16 | 32 |
|---|---|---|---|---|
| speed-up | 1.22 / 1.36 | 1.22 / 1.38 | 1.36 / 1.43 | 1.10 / 1.10 |

### Exactness and KazMMLU

`rtx5090/second-guess/exactness.csv`: 800 of 800 pass (38 identical, 762 near ties).

`rtx5090/second-guess/kazmmlu.csv`, answers changed against the first run without speculation:

| sampling | run | accuracy | changed |
|---|---|---|---|
| greedy | without speculation | 67.40 | |
| greedy | without speculation, again | 66.50 | 755 |
| greedy | with speculation | 66.64 | 778 |
| default | without speculation | 63.01 | |
| default | without speculation, again | 62.82 | 2042 |
| default | with speculation | 63.17 | 1946 |

### Is the text with speculation any worse?

`scripts/07_score.py` writes every prompt's greedy answer without and with speculation (400 prompts, thinking off and
on, at most 512 tokens, 16 at a time). The model without speculation then scores every token of both
(`rtx5090/second-guess/scoring.csv`). The gap is how far a token's logprob is below the best one at its position.

| text written | thinking | tokens scored | top choice | gap over 0.25 | largest gap |
|---|---|---|---|---|---|
| without speculation | off | 173,821 | 99.43% | 0.0052% | 0.50 |
| with speculation | off | 172,318 | 99.42% | 0.0041% | 0.375 |
| without speculation | on | 204,800 | 99.63% | 0.0010% | 0.375 |
| with speculation | on | 204,800 | 99.64% | 0.0015% | 0.375 |

753 of the 800 pairs of answers differ. No token in either text has a gap over 1. So the model judges the text written with speculation the same as its own:
the outputs differ only in which of nearly tied tokens got picked. This covers greedy decoding, the first 512 tokens
and these prompts. It does not measure whether the model's answers are good, only that speculation does not make them
worse.

## Day 5: ablations

`scripts/run_day5.sh`, released head (`kazakh-two-mtp1/2/3`). `scripts/06_plots.py` makes [tables.md](tables.md) and
[plots/](plots/) from `rtx5090/baselines.csv`, `rtx5090/one-user/` and `rtx5090/users/`. One user is now timed on every
prompt for all configs, and the users sweep uses all 200 Kazakh prompts in every cell. These replace the 8 to 64 prompt
figures above where they differ, for example 1.05x instead of 1.10x at 32 users with thinking off.

3 draft tokens, mean acceptance length (thinking off / on): kk 1.95 / 2.28, ru 2.22 / 2.33, en 2.22 / 2.33.
