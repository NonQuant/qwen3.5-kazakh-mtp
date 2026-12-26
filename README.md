# qwen3.5-kazakh-mtp

Giving ISSAI's `Qwen3.5-4B-Kazakh` back the multi-token-prediction (MTP) draft head that base Qwen3.5 ships with, retrained for Kazakh.

Work in progress. No speed-up results yet. This is an independent project, not an official ISSAI release.

## Check the gap

The script needs only Python 3.10+ and reads file indexes and headers, not the weights:

```bash
python scripts/00_check_weights.py Qwen/Qwen3.5-4B issai/Qwen3.5-4B-Kazakh
```

It also takes local checkpoint folders.

## License

Apache-2.0. See [NOTICE](NOTICE) for the models this builds on.
