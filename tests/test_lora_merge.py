"""
tests/test_lora_merge.py - In-memory LoRA merge and model input-device detection.

Verifies:
1. LOCAL_MERGE_LORA parsing (enabled by default, falsy values disable it).
2. Merged mode: merge_and_unload() is called once and nothing is saved to disk.
3. Unmerged fallback: LOCAL_MERGE_LORA=0, and a failed merge reloads a clean unmerged model.
4. 4-bit NF4 loading is never merged and remains compatible.
5. Repeated loading hits the cache; merged and unmerged use separate cache entries.
6. Missing adapter raises LORA_ADAPTER_NOT_FOUND without attempting a load.
7. _model_input_device() regression: real torch devices are detected (previously always "cpu").
"""

import json
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

import local_model_service as lms


# ===========================================================================
# Helpers
# ===========================================================================

def _fake_adapter_dir(tmp_path, name="adapter"):
    path = tmp_path / name
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": lms.DEFAULT_BASE_MODEL}), encoding="utf-8"
    )
    (path / "adapter_model.safetensors").write_bytes(b"")
    return str(path)


def _loader_patches(peft_model, cuda=False):
    """Patch HF/PEFT entry points used inside _load_model_and_tokenizer."""
    tokenizer = MagicMock()
    tokenizer.pad_token = "<pad>"
    return [
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=MagicMock(name="base_model")),
        patch("peft.PeftModel.from_pretrained", return_value=peft_model),
        patch("torch.cuda.is_available", return_value=cuda),
        patch("torch.cuda.is_bf16_supported", return_value=True),
    ]


def _run_loader(peft_model, cuda=False, extra=(), **kwargs):
    patches = _loader_patches(peft_model, cuda=cuda) + list(extra)
    for p in patches:
        p.start()
    try:
        return lms._load_model_and_tokenizer(lms.DEFAULT_BASE_MODEL, "/fake/adapter", **kwargs)
    finally:
        for p in reversed(patches):
            p.stop()


# ===========================================================================
# 1. Environment switch
# ===========================================================================

@pytest.mark.parametrize("value,expected", [
    (None, True), ("", True), ("1", True), ("true", True), ("on", True),
    ("0", False), ("false", False), ("No", False), (" off ", False),
])
def test_merge_env_switch(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("LOCAL_MERGE_LORA", raising=False)
    else:
        monkeypatch.setenv("LOCAL_MERGE_LORA", value)
    assert lms.is_lora_merge_enabled() is expected


def test_adapter_status_reports_merge_mode(monkeypatch, tmp_path):
    path = _fake_adapter_dir(tmp_path)
    monkeypatch.delenv("LOCAL_LOAD_IN_4BIT", raising=False)
    monkeypatch.delenv("LOCAL_MERGE_LORA", raising=False)
    status = lms.get_adapter_status(path)
    assert status["merge_lora"] is True
    assert "LoRA merged in memory" in status["message"]

    monkeypatch.setenv("LOCAL_LOAD_IN_4BIT", "1")
    status = lms.get_adapter_status(path)
    assert status["merge_lora"] is False
    assert "4-bit NF4" in status["message"]


# ===========================================================================
# 2-4. Loader behaviour
# ===========================================================================

def test_merged_mode_merges_in_memory_and_never_saves():
    peft_model = MagicMock(name="peft_model")
    merged = MagicMock(name="merged_model")
    peft_model.merge_and_unload.return_value = merged

    model, _ = _run_loader(peft_model, merge_lora=True)

    peft_model.merge_and_unload.assert_called_once()
    assert model is merged
    merged.eval.assert_called_once()
    for m in (peft_model, merged):
        m.save_pretrained.assert_not_called()
        m.push_to_hub.assert_not_called()


def test_unmerged_mode_keeps_peft_model():
    peft_model = MagicMock(name="peft_model")
    model, _ = _run_loader(peft_model, merge_lora=False)
    peft_model.merge_and_unload.assert_not_called()
    assert model is peft_model


def test_failed_merge_reloads_clean_unmerged_model():
    broken = MagicMock(name="broken_peft_model")
    broken.merge_and_unload.side_effect = RuntimeError("merge exploded")
    clean = MagicMock(name="clean_peft_model")

    patches = _loader_patches(broken)
    patches[2] = patch("peft.PeftModel.from_pretrained", side_effect=[broken, clean])
    for p in patches:
        p.start()
    try:
        model, _ = lms._load_model_and_tokenizer(lms.DEFAULT_BASE_MODEL, "/fake/adapter", merge_lora=True)
    finally:
        for p in reversed(patches):
            p.stop()

    assert model is clean
    clean.merge_and_unload.assert_not_called()


def test_4bit_loading_is_never_merged():
    peft_model = MagicMock(name="peft_model_4bit")
    extra = [
        patch("transformers.BitsAndBytesConfig", MagicMock()),
        patch.dict(sys.modules, {"bitsandbytes": MagicMock()}),
    ]
    model, _ = _run_loader(peft_model, cuda=True, extra=extra, load_in_4bit=True, merge_lora=True)
    peft_model.merge_and_unload.assert_not_called()
    assert model is peft_model


# ===========================================================================
# 5-6. Cache behaviour and missing adapter
# ===========================================================================

def test_repeated_loading_uses_cache_and_separates_merge_modes(monkeypatch, tmp_path):
    path = _fake_adapter_dir(tmp_path, "cache_adapter")
    monkeypatch.delenv("LOCAL_LOAD_IN_4BIT", raising=False)
    monkeypatch.delenv("LOCAL_MERGE_LORA", raising=False)
    calls = []

    def fake_loader(base, adapter, load_in_4bit=False, merge_lora=False):
        calls.append((load_in_4bit, merge_lora))
        return MagicMock(name=f"model_merge={merge_lora}"), MagicMock(name="tok")

    with patch("local_model_service._load_model_and_tokenizer", side_effect=fake_loader):
        first = lms.load_cached_peft_model(adapter_path=path)
        second = lms.load_cached_peft_model(adapter_path=path)
        unmerged = lms.load_cached_peft_model(adapter_path=path, merge_lora=False)
        unmerged_again = lms.load_cached_peft_model(adapter_path=path, merge_lora=False)

    assert first is second
    assert unmerged is unmerged_again
    assert first is not unmerged
    assert calls == [(False, True), (False, False)]


def test_explicit_4bit_disables_merge_in_cache_key(tmp_path):
    path = _fake_adapter_dir(tmp_path, "nf4_adapter")
    calls = []

    def fake_loader(base, adapter, load_in_4bit=False, merge_lora=False):
        calls.append((load_in_4bit, merge_lora))
        return MagicMock(), MagicMock()

    with patch("local_model_service._load_model_and_tokenizer", side_effect=fake_loader):
        lms.load_cached_peft_model(adapter_path=path, load_in_4bit=True, merge_lora=True)
    assert calls == [(True, False)]


def test_missing_adapter_raises_without_loading(tmp_path):
    with patch("local_model_service._load_model_and_tokenizer") as loader:
        with pytest.raises(FileNotFoundError, match="LORA_ADAPTER_NOT_FOUND"):
            lms.load_cached_peft_model(adapter_path=str(tmp_path / "does_not_exist"))
    loader.assert_not_called()


# ===========================================================================
# 7. _model_input_device regression
# ===========================================================================

def test_model_input_device_detects_real_cpu_module():
    dev = lms._model_input_device(torch.nn.Linear(2, 2))
    assert isinstance(dev, torch.device) and dev.type == "cpu"


def test_model_input_device_prefers_hf_device_attribute():
    model = MagicMock()
    model.device = torch.device("meta")
    assert lms._model_input_device(model) == torch.device("meta")


def test_model_input_device_falls_back_for_mocks_without_parameters():
    model = MagicMock()
    model.parameters.return_value = iter([])
    assert lms._model_input_device(model) == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_model_input_device_detects_cuda_module():
    dev = lms._model_input_device(torch.nn.Linear(2, 2).cuda())
    assert isinstance(dev, torch.device) and dev.type == "cuda"
