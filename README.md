# qwen3.5-kazakh-mtp

Giving ISSAI's `Qwen3.5-4B-Kazakh` back the multi-token-prediction (MTP) draft head that base Qwen3.5 ships with, retrained for Kazakh.

Work in progress. Results so far are in [results/README.md](results/README.md). This is an independent project, not an official ISSAI release.

## Check the gap

The script needs only Python 3.10+ and reads file indexes and headers, not the weights:

```bash
python scripts/00_check_weights.py Qwen/Qwen3.5-4B issai/Qwen3.5-4B-Kazakh
```

It also takes local checkpoint folders.

## Setup

Tested on Ubuntu 24.04 with an RTX 3090 (24 GB), Python 3.12, vLLM 0.36.0, PyTorch 2.14.0+cu132 and transformers 5.27.1.

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python --torch-backend=auto vllm==0.36.0 "transformers>=5.0"
```

```bash
scripts/smoke_test.sh issai/Qwen3.5-4B-Kazakh
```

## License

Apache-2.0. See [NOTICE](NOTICE) for the models this builds on.
