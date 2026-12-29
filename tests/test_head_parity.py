"""Our head has to agree with the main model as often as vLLM's does.

The GPU test runs only with PARITY_OUTPUTS set to the greedy answers vLLM's
`base-mtp1` run saved, and PARITY_ACCEPTANCE to the share of drafts vLLM
accepted in that run:

    PARITY_OUTPUTS=results/rtx5090/logs/base-mtp1_en_off_greedy.jsonl \\
    PARITY_ACCEPTANCE=0.7 pytest -s tests/test_head_parity.py

With greedy sampling and one draft token, vLLM accepts a draft exactly when the
head's first choice for token t+2 is the main model's first choice.
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from kazakh_mtp import bench, mtp_head  # noqa: E402

BASE = "Qwen/Qwen3.5-4B"
TOLERANCE = 0.02


def test_names_match_the_checkpoint():
    config = transformers.Qwen3_5TextConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        intermediate_size=32, num_hidden_layers=4, vocab_size=100,
        mtp_num_hidden_layers=1,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7,
                         "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0]},
    )
    head = mtp_head.MTPHead(config)
    names = {name for name, _ in head.named_parameters()}

    assert len(names) == 15
    assert {"fc.weight", "norm.weight", "layers.0.self_attn.q_proj.weight"} <= names
    assert head(torch.randn(2, 5, 64), torch.randn(2, 5, 64)).shape == (2, 5, 64)


@pytest.mark.skipif("PARITY_OUTPUTS" not in os.environ, reason="needs a GPU and vLLM outputs")
def test_agreement_matches_vllm():
    from huggingface_hub import snapshot_download

    folder = snapshot_download(BASE, local_files_only=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        folder, dtype=torch.bfloat16
    ).cuda().eval()
    main = model.model.language_model
    head = mtp_head.load_head(folder, main.config).cuda().eval()
    weight = main.embed_tokens.weight

    prompts = {p["id"]: p["prompt"] for p in bench.load_prompts(ROOT / "prompts" / "en.jsonl")}
    agree = total = 0
    with open(os.environ["PARITY_OUTPUTS"], encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    for record in records:
        start = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompts[record["id"]]}],
            add_generation_prompt=True, enable_thinking=False, tokenize=True,
            return_dict=False,
        )
        answer = tokenizer.encode(record["text"], add_special_tokens=False)
        ids = torch.tensor([start + answer], device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = main(input_ids=ids, use_cache=False).last_hidden_state
            drafted = head(hidden[:, :-1], main.embed_tokens(ids[:, 1:]))
            first = len(start) - 1  # the first position that drafts a new token
            want = head.logits(hidden[:, first + 1:], weight).argmax(-1)
            got = head.logits(drafted[:, first:], weight).argmax(-1)
        agree += int((want == got).sum())
        total += want.numel()
    share = agree / total
    expected = float(os.environ["PARITY_ACCEPTANCE"])
    print(f"agreement {share:.4f} over {total} tokens, vLLM accepted {expected:.4f}")
    assert abs(share - expected) <= TOLERANCE
