#!/usr/bin/env python3
"""Does speculation change answers on KazMMLU?

Three runs per sampling setting: without speculation, without speculation
again, and with speculation. The second plain run sends the questions in
another order, so its batches and sampling seeds differ: the answers it flips
are the level of chance to compare speculation against.

KazMMLU is CC BY-NC 4.0, so only question ids and answer letters are saved.
"""

import argparse
import csv
import importlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from kazakh_mtp import bench  # noqa: E402

runner = importlib.import_module("01_bench")

REPO = "MBZUAI/KazMMLU"
REVISION = "567b9e3fea223afc7d7ea98f7255c4c5b140f91a"
INSTRUCTION = {
    "Kazakh": "Қысқаша талдаңыз да, соңғы жолға «Жауабы: X» деп жазыңыз, мұндағы X — дұрыс нұсқаның әрпі.",
    "Russian": "Кратко порассуждайте и в последней строке напишите «Ответ: X», где X — буква верного варианта.",
}
ANSWER = re.compile(r"(?:Жауабы|Жауап|Ответ|Answer)\W{0,8}([A-EАВСЕ])(?!\w)", re.IGNORECASE)
LATIN = str.maketrans("АВСЕ", "ABCE")


def parse_answer(text):
    """The letter after the last "answer" marker, or "" if there is none."""
    found = ANSWER.findall(text)
    return found[-1].upper().translate(LATIN) if found else ""


def question(row):
    options = "\n".join(
        f"{letter}. {row[f'Option {letter}'].strip()}"
        for letter in "ABCDE"
        if row[f"Option {letter}"].strip()
    )
    return {
        "id": f"{row['Subset']}/{row['ID']}",
        "language": row["Language"],
        "gold": row["Answer Key"].strip(),
        "prompt": f"{row['Question'].strip()}\n\n{options}\n\n{INSTRUCTION[row['Language']]}",
    }


def load_questions(per_subject, seed=0):
    """Up to `per_subject` random test questions from every subject."""
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION))
    questions = []
    for path in sorted(folder.glob("*/test.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        picked = random.Random(seed).sample(rows, min(per_subject, len(rows)))
        questions += [question(row) for row in picked]
    return questions


def ask(url, model, questions, sampling, order):
    """Answer texts in question order, sent to the server in `order`."""
    row, results = bench.run_cell(
        url, model, [questions[i] for i in order], thinking=False,
        sampling=sampling, concurrency=32, max_tokens=512,
    )
    texts = [None] * len(questions)
    for index, result in zip(order, results):
        texts[index] = result["text"]
    return texts, row


def compare(gold, a, b):
    """Accuracy of two runs and the answers that changed between them."""
    right_a = [x == g for x, g in zip(a, gold)]
    right_b = [x == g for x, g in zip(b, gold)]
    return {
        "accuracy_a": round(100 * sum(right_a) / len(gold), 2),
        "accuracy_b": round(100 * sum(right_b) / len(gold), 2),
        "answers_changed": sum(x != y for x, y in zip(a, b)),
        "right_to_wrong": sum(x and not y for x, y in zip(right_a, right_b)),
        "wrong_to_right": sum(y and not x for x, y in zip(right_a, right_b)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plain", default="kazakh", choices=runner.CONFIGS)
    parser.add_argument("--spec", default="kazakh-mtp2", choices=runner.CONFIGS)
    parser.add_argument("--per-subject", type=int, default=200)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    questions = load_questions(args.per_subject)
    straight = list(range(len(questions)))
    shuffled = random.Random(1).sample(straight, len(straight))
    print(len(questions), "questions", flush=True)

    texts, stats = {}, {}
    for config, runs in (
        (args.plain, (("plain", straight), ("plain_again", shuffled))),
        (args.spec, (("speculation", straight),)),
    ):
        model, spec = runner.CONFIGS[config]
        with runner.Server(model, spec, args.port, logs / f"kazmmlu_{config}.log") as server:
            for run, order in runs:
                for sampling in bench.SAMPLING:
                    texts[run, sampling], stats[run, sampling] = ask(
                        server.url, model, questions, sampling, order
                    )
                    print(run, sampling, "done", flush=True)
    (logs / "kazmmlu_texts.json").write_text(json.dumps(
        {f"{run}/{sampling}": value for (run, sampling), value in texts.items()},
        ensure_ascii=False,
    ))
    answers = {key: [parse_answer(t) for t in value] for key, value in texts.items()}

    with (args.out / "kazmmlu_answers.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["question", "language", *(f"{r}/{s}" for r, s in answers)])
        for index, item in enumerate(questions):
            writer.writerow(
                [item["id"], item["language"], *(value[index] for value in answers.values())]
            )

    rows = []
    for sampling in bench.SAMPLING:
        for language in (*INSTRUCTION, "all"):
            keep = [i for i, q in enumerate(questions) if language in ("all", q["language"])]
            if not keep:
                continue
            gold = [questions[i]["gold"] for i in keep]
            plain = [answers["plain", sampling][i] for i in keep]
            for other in ("plain_again", "speculation"):
                run = [answers[other, sampling][i] for i in keep]
                rows.append({
                    "sampling": sampling, "language": language, "questions": len(keep),
                    "a": "plain", "b": other, **compare(gold, plain, run),
                    "no_answer_a": plain.count(""), "no_answer_b": run.count(""),
                    "acceptance_length_b": stats[other, sampling]["mean_acceptance_length"],
                })
    with (args.out / "kazmmlu.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(*row.values(), flush=True)


if __name__ == "__main__":
    main()
