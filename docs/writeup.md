# Giving Qwen3.5-4B-Kazakh its draft head back

The trained model is on Hugging Face:
[NonQuant/Qwen3.5-4B-Kazakh-MTP](https://huggingface.co/NonQuant/Qwen3.5-4B-Kazakh-MTP).

## The gap

`Qwen3.5-4B` ships 15 `mtp.*` tensors: a one-layer head that guesses the next tokens so that the main model can check
several in one step. ISSAI's `Qwen3.5-4B-Kazakh` ships none, so it cannot use this built-in speculative decoding.
`scripts/00_check_weights.py` shows the difference from the file headers.

## What was done

1. **Copy the head** from original Qwen into the Kazakh checkpoint (`02_transplant.py`). It runs, but its guesses on
   Kazakh are poor: the Kazakh model's hidden states moved in continued pretraining and it gained new tokens.
2. **Generate training text** with the Kazakh model itself (`03_gen_data.py`): 42.8M tokens, 60% Kazakh, 24% Russian,
   16% English, from Aya and OASST2 prompts that are not in the evaluation sets.
3. **Train the head**, main model frozen (`04_train_mtp.py`), 2 epochs.
4. **Train the second guess.** vLLM makes it by running the head again on its own first guess, which step 3 never
   trained. Two more epochs on both raised held-out Kazakh agreement for the second guess from 62% to 72%.

Everything ran on one RTX 5090 with vLLM 0.36.0.

## Acceptance

Mean tokens produced per model step on held-out prompts (200 Kazakh, 100 Russian, 100 English), thinking off / on:

| trained head | Kazakh | Russian | English |
|---|---|---|---|
| 1 draft token | 1.54 / 1.66 | 1.62 / 1.67 | 1.66 / 1.67 |
| 2 draft tokens | 1.81 / 2.06 | 1.99 / 2.09 | 2.04 / 2.08 |
| 3 draft tokens | 1.95 / 2.28 | 2.22 / 2.33 | 2.22 / 2.33 |
| original Qwen, own head, 2 tokens | 1.91 / 2.14 | 1.98 / 2.15 | 2.08 / 2.18 |

With 2 tokens, the untrained copy gets 1.33 / 1.77 on Kazakh. n-gram speculation, which needs no head, gets
1.08 / 1.17.

![Acceptance by language](../results/plots/acceptance.png)

## Speed

One user, every prompt, one run each, speed-up over no speculation (thinking off / on):

| 2 draft tokens | Kazakh | Russian | English |
|---|---|---|---|
| copied head | 0.91x / 1.19x | 1.14x / 1.28x | 1.38x / 1.37x |
| trained head | 1.25x / 1.38x | 1.36x / 1.40x | 1.39x / 1.40x |
| original Qwen, own head | 1.31x / 1.44x | 1.38x / 1.44x | 1.46x / 1.47x |

![One-user speed-up](../results/plots/speedup.png)

Kazakh by number of users, all 200 prompts in every cell:

| draft tokens | 1 | 4 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| 1 | 1.21x / 1.26x | 1.18x / 1.19x | 1.37x / 1.36x | 1.17x / 1.15x | 1.03x / 1.04x |
| 2 | 1.25x / 1.38x | 1.20x / 1.31x | 1.34x / 1.48x | 1.05x / 1.14x | 0.90x / 1.01x |
| 3 | 1.18x / 1.37x | 1.15x / 1.30x | 1.24x / 1.42x | 0.96x / 1.11x | 0.77x / 0.88x |

![Speed-up by number of users](../results/plots/users.png)

A third draft token raises the tokens per step, yet it never gives the best speed: the extra
drafting costs more than it saves. With more users, more drafting pays off less, so with thinking off one token beats
two from 32 users, and at 64 users speculation is not worth running.

## Is the output the same?

Not token for token. Over 400 prompts with thinking off and on, at most 512 tokens, one request at a time, only 38 of
800 answer pairs were identical. The other 762 first differ where the top two tokens are at most 0.25 logprob apart in
the run without speculation, which is the rule this project set. vLLM itself is not deterministic here: the same model
without speculation also changes its answers when requests are batched.

Two checks on whether the different text is worse:

- **Scoring.** The model without speculation scored every token of both versions of 800 greedy answers. It picked the
  token as its top choice 99.43% of the time in text written without speculation and 99.42% with it (thinking off;
  99.63% and 99.64% with thinking on). No token in either was more than 1 logprob below the best.
- **KazMMLU** (6,910 questions, thinking off, greedy): 67.40 without speculation, 66.50 on a second run without it,
  66.64 with it. Speculation moves the result no more than rerunning does. These accuracies count truncated answers as
  wrong and are not comparable with published scores.

## Where it falls short

- Kazakh with thinking off misses both targets: 1.81 tokens per step against 1.87, and 1.25x against 1.3x. The second
  guess is now about as good as original Qwen's; the first is behind (54% accepted against 60%).
- The gain does not survive heavy load.
- Only the 4B model, BF16, one GPU and one engine were measured.
- The speed tables are one run per cell. Earlier repeated runs mostly agreed within 5%.

## Reproducing

`scripts/reproduce.sh` regenerates the tables and charts here into `results/repro/`. It has not been run end to end.
