#!/usr/bin/env python3
"""Train the MTP head with the main model frozen (Day 3 code, Day 4 run).

The loss is the KL from the main model's distribution for token t+2 to the
head's, on generated tokens. The head starts from the transplanted weights.
With --second-weight above 0 the second guess, for token t+3, is trained too.
"""

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from kazakh_mtp import data, mtp_head  # noqa: E402

CHUNK = 1024  # positions whose full-vocabulary logits are in memory at once


def _chunk_loss(drafted, teacher, weight):
    target = F.log_softmax(F.linear(teacher, weight).float(), dim=-1)
    guess = F.log_softmax(F.linear(drafted, weight).float(), dim=-1)
    kl = (target.exp() * (target - guess)).sum()
    agree = (guess.argmax(-1) == target.argmax(-1)).sum()
    return kl, agree


def distill(drafted, hidden, weight, mask):
    """(summed KL, agreeing positions, positions).

    drafted[:, i] is the head's state at position i, which predicts token i+2.
    hidden[:, i+1] is the main model's state that predicts the same token.
    """
    drafted = drafted[:, : mask.shape[1]][mask]
    teacher = hidden[:, 1:][mask]
    kl = drafted.new_zeros((), dtype=torch.float32)
    agree = 0
    for start in range(0, len(drafted), CHUNK):
        part = slice(start, start + CHUNK)
        # Recompute the logits on the way back instead of keeping them.
        loss, same = checkpoint(
            _chunk_loss, drafted[part], teacher[part], weight, use_reentrant=False
        )
        kl = kl + loss
        agree += int(same)
    return kl, agree, len(drafted)


def collate(batch, device):
    """Pad on the right. The mask marks head positions 0 .. length-2 to train."""
    length = max(len(ids) for ids, _ in batch)
    ids = torch.zeros(len(batch), length, dtype=torch.long)
    mask = torch.zeros(len(batch), length - 1, dtype=torch.bool)
    for row, (tokens, first) in enumerate(batch):
        ids[row, : len(tokens)] = torch.tensor(tokens)
        mask[row, first : len(tokens) - 1] = True
    return ids.to(device), mask.to(device)


def step(main, head, batch, device, second=False):
    """One (summed KL, agreeing positions, positions) for each guess."""
    ids, mask = collate(batch, device)
    weight = main.embed_tokens.weight
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            hidden = main(input_ids=ids, use_cache=False).last_hidden_state
        next_embeds = main.embed_tokens(ids[:, 1:])
        if not second:
            drafted = head(hidden[:, :-1], next_embeds)
            return [distill(drafted, hidden, weight, mask)]
        # The token after next is the one an accepted first guess would be.
        after = F.pad(ids[:, 2:], (0, 1))
        one, two = head.two_guesses(
            hidden[:, :-1], next_embeds, main.embed_tokens(after)
        )
        return [
            distill(one, hidden, weight, mask),
            distill(two, hidden[:, 1:], weight, mask[:, :-1] & mask[:, 1:]),
        ]


@torch.no_grad()
def evaluate(main, head, held_out, device, second=False):
    """Top-1 agreement with the main model, per guess and language."""
    out = [{} for _ in range(1 + second)]
    for language, batches in held_out.items():
        sums = [[0, 0] for _ in out]
        for batch in batches:
            for total, (_, same, count) in zip(sums, step(main, head, batch, device, second)):
                total[0] += same
                total[1] += count
        for guess, (agree, count) in zip(out, sums):
            guess[language] = round(agree / count, 4)
    return dict(zip(("agreement", "agreement_second"), out))


def save(head, path):
    from safetensors.torch import save_file

    tensors = {
        mtp_head.PREFIX + name: value.detach().to(torch.bfloat16).cpu().contiguous()
        for name, value in head.state_dict().items()
    }
    save_file(tensors, path, metadata={"format": "pt"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=str(ROOT / "checkpoints" / "kazakh-transplant"))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--init", help="checkpoint to take the head from, default: --model")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "head")
    parser.add_argument("--second-weight", type=float, default=0.0,
                        help="weight of the second guess in the loss")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-tokens", type=int, default=16384)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-sequences", type=int, default=150, help="per language")
    parser.add_argument("--max-steps", type=int, help="stop early, for a trial run")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    train, held = [], collections.defaultdict(list)
    for record in data.read_records(args.data):
        item = data.sequence(record)
        if len(item[0]) - 1 <= item[1]:
            continue
        if not data.is_held_out(record["id"]):
            train.append(item)
        elif len(held[record["language"]]) < args.eval_sequences:
            held[record["language"]].append(item)
    held = {k: data.batches(v, args.batch_tokens) for k, v in held.items()}
    tokens = sum(len(ids) for ids, _ in train)
    print(f"{len(train)} sequences, {tokens / 1e6:.1f}M tokens", flush=True)

    from transformers import AutoModelForImageTextToText

    device = "cuda"
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    text = model.model.language_model.to(device).eval().requires_grad_(False)
    head = mtp_head.load_head(args.init or args.model, text.config).to(device).float()
    second = args.second_weight > 0

    epochs = [data.batches(train, args.batch_tokens, seed=e) for e in range(args.epochs)]
    total = sum(map(len, epochs))
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = max(total // 20, 1)

    def scale(n):
        if n < warmup:
            return (n + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (n - warmup) / max(total - warmup, 1)))

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    log = (args.out / "train_log.jsonl").open("a")

    def report(**row):
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    report(step=0, **evaluate(text, head, held, device, second))
    done, seen, kl_sum, agree_sum, count_sum = 0, 0, 0.0, 0, 0
    begin = time.time()
    for batch in (b for epoch in epochs for b in epoch):
        if done == total:
            break
        guesses = step(text, head, batch, device, second)
        kl, agree, count = guesses[0]
        loss = kl / count
        if second:
            kl_two, _, count_two = guesses[1]
            loss = loss + args.second_weight * kl_two / count_two
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        done += 1
        seen += sum(len(ids) for ids, _ in batch)
        kl_sum, agree_sum, count_sum = kl_sum + kl.item(), agree_sum + agree, count_sum + count
        if done % 50 == 0 or done == total:
            report(step=done, of=total, kl=round(kl_sum / count_sum, 4),
                   train_agreement=round(agree_sum / count_sum, 4),
                   tokens_per_s=round(seen / (time.time() - begin)))
            kl_sum, agree_sum, count_sum = 0.0, 0, 0
        if done % args.eval_every == 0 or done == total:
            report(step=done, **evaluate(text, head, held, device, second))
            save(head, args.out / "mtp.safetensors")


if __name__ == "__main__":
    main()
