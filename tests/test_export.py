import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "05_export.py"
spec = importlib.util.spec_from_file_location("export", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def save(path, value, size=2):
    safetensors_torch.save_file({"mtp.fc.weight": torch.full((size,), value)}, path)
    return path


def test_replaces_only_the_head(tmp_path):
    template = tmp_path / "template"
    template.mkdir()
    (template / "config.json").write_text("{}")
    save(template / script.SHARD, 1.0)
    out = tmp_path / "out"

    script.export(template, save(tmp_path / "head.safetensors", 2.0), out)

    assert (out / "config.json").is_symlink()
    head = safetensors_torch.load_file(out / script.SHARD)
    assert torch.equal(head["mtp.fc.weight"], torch.full((2,), 2.0))
    old = safetensors_torch.load_file(template / script.SHARD)
    assert torch.equal(old["mtp.fc.weight"], torch.full((2,), 1.0))


def test_refuses_a_different_shape(tmp_path):
    template = tmp_path / "template"
    template.mkdir()
    save(template / script.SHARD, 1.0)

    with pytest.raises(ValueError):
        script.export(template, save(tmp_path / "head.safetensors", 2.0, 3), tmp_path / "out")


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([{"step": 0, "agreement": {}}], False),
        ([{"step": 50, "of": 100}, {"step": 50, "agreement": {}}], False),
        ([{"step": 100, "of": 100}, {"step": 100, "agreement": {}}], True),
    ],
)
def test_finished(tmp_path, rows, expected):
    log = tmp_path / "train_log.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert script.finished(log) is expected
