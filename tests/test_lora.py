"""LoRA adapter support: identity/fingerprinting, request plumbing, loaders. CPU-only."""
import json
import os
import sys

import pytest

from eval_anything import runner
from eval_anything.runner import (
    _adapter_identity,
    _build_lora_request,
    _check_lora_rank,
    _lora_int_id,
    _run_fingerprint,
)
from eval_anything.utils.generation import GenerationResult
from tests.conftest import FakeLLM, FakeLoRARequest, FakeVllmLLM, StubTokenizer

_CFG = {"name": "t", "dataset": "d", "question_field": "q", "answer_field": "a", "scorer": "number_extract"}


class TestAdapterIdentity:
    def test_fields(self, fake_adapter):
        path = fake_adapter()
        ident = _adapter_identity(path)
        assert ident["path"] == os.path.abspath(path)
        assert ident["weights_file"] == "adapter_model.safetensors"
        assert len(ident["weights_sha256"]) == 64
        assert ident["rank"] == 8

    def test_relative_path_resolved(self, fake_adapter, monkeypatch):
        path = fake_adapter()
        monkeypatch.chdir(os.path.dirname(path))
        assert _adapter_identity(os.path.basename(path))["path"] == os.path.abspath(path)

    def test_missing_dir(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            _adapter_identity(str(tmp_path / "nope"))

    def test_missing_weights(self, tmp_path):
        (tmp_path / "adapter_config.json").write_text("{}")
        with pytest.raises(FileNotFoundError, match="adapter_model"):
            _adapter_identity(str(tmp_path))

    def test_missing_config(self, tmp_path):
        (tmp_path / "adapter_model.safetensors").write_bytes(b"w")
        with pytest.raises(FileNotFoundError, match="adapter_config.json"):
            _adapter_identity(str(tmp_path))

    def test_bin_weights_fallback(self, tmp_path):
        (tmp_path / "adapter_config.json").write_text("{}")
        (tmp_path / "adapter_model.bin").write_bytes(b"w")
        assert _adapter_identity(str(tmp_path))["weights_file"] == "adapter_model.bin"


class TestAdapterFingerprint:
    def _fp(self, adapter):
        return _run_fingerprint(["Qwen/Qwen3-1.7B"], [_CFG], {"temperature": 1.0}, adapter=adapter)

    def test_same_adapter_same_fingerprint(self, fake_adapter):
        path = fake_adapter()
        assert self._fp(_adapter_identity(path)) == self._fp(_adapter_identity(path))

    def test_weights_change_at_same_path_changes_fingerprint(self, fake_adapter):
        path = fake_adapter(weights=b"step-100")
        fp1 = self._fp(_adapter_identity(path))
        fake_adapter(weights=b"step-200")  # overwrite in place
        fp2 = self._fp(_adapter_identity(path))
        assert fp1 != fp2

    def test_different_path_same_weights_changes_fingerprint(self, fake_adapter):
        a = _adapter_identity(fake_adapter(name="ckpt-a"))
        b = _adapter_identity(fake_adapter(name="ckpt-b"))
        assert a["weights_sha256"] == b["weights_sha256"]
        assert self._fp(a) != self._fp(b)

    def test_adapter_vs_no_adapter(self, fake_adapter):
        assert self._fp(None) != self._fp(_adapter_identity(fake_adapter()))


class TestLoraRequest:
    def test_int_id_stable_and_positive(self, fake_adapter):
        ident = _adapter_identity(fake_adapter())
        assert _lora_int_id(ident) == _lora_int_id(dict(ident))
        assert 1 <= _lora_int_id(ident) < 2**31

    def test_int_id_changes_with_weights(self, fake_adapter):
        path = fake_adapter(weights=b"a")
        id1 = _lora_int_id(_adapter_identity(path))
        fake_adapter(weights=b"b")
        assert _lora_int_id(_adapter_identity(path)) != id1

    def test_build_request(self, fake_vllm, fake_adapter):
        ident = _adapter_identity(fake_adapter(name="checkpoint-500"))
        req = _build_lora_request(ident)
        assert isinstance(req, FakeLoRARequest)
        assert req.lora_path == ident["path"]
        assert req.lora_int_id == _lora_int_id(ident)
        assert req.lora_name.startswith("checkpoint-500-")

    def test_rank_check(self):
        _check_lora_rank({"rank": 64}, 64)
        _check_lora_rank({"rank": None}, 64)
        with pytest.raises(ValueError, match="max_lora_rank 128"):
            _check_lora_rank({"rank": 128}, 64)


class TestBatchedGenerateLora:
    def test_lora_request_reaches_generate(self, fake_vllm):
        from eval_anything.utils.generation import batched_generate
        llm = FakeLLM()
        req = FakeLoRARequest("a", 1, "/x")
        batched_generate(llm, ["p"], lora_request=req)
        assert llm.calls[0]["kwargs"]["lora_request"] is req

    def test_no_lora_kwarg_when_none(self, fake_vllm):
        from eval_anything.utils.generation import batched_generate
        llm = FakeLLM()
        batched_generate(llm, ["p"])
        assert "lora_request" not in llm.calls[0]["kwargs"]


class TestVllmLoader:
    def test_enable_lora_passed(self, fake_vllm):
        from eval_anything.models.loader import load_model
        load_model("m", enable_lora=True, max_lora_rank=32)
        kw = FakeVllmLLM.instances[-1].kwargs
        assert kw["enable_lora"] is True
        assert kw["max_lora_rank"] == 32

    def test_lora_kwargs_absent_by_default(self, fake_vllm):
        from eval_anything.models.loader import load_model
        load_model("m")
        kw = FakeVllmLLM.instances[-1].kwargs
        assert "enable_lora" not in kw and "max_lora_rank" not in kw


class TestHfLoader:
    def test_missing_peft_clear_error(self, monkeypatch):
        from eval_anything.models.loader_hf import _wrap_with_lora
        monkeypatch.setitem(sys.modules, "peft", None)
        with pytest.raises(ImportError, match="peft"):
            _wrap_with_lora(object(), "/some/adapter")

    def test_uses_peft_model(self, monkeypatch):
        import types

        from eval_anything.models.loader_hf import _wrap_with_lora
        calls = []
        fake_peft = types.ModuleType("peft")

        class PeftModel:
            @staticmethod
            def from_pretrained(model, path):
                calls.append((model, path))
                return "wrapped"

        fake_peft.PeftModel = PeftModel
        monkeypatch.setitem(sys.modules, "peft", fake_peft)
        base = object()
        assert _wrap_with_lora(base, "/a") == "wrapped"
        assert calls == [(base, "/a")]


def _run_lora_eval(monkeypatch, tmp_path, fake_adapter, patch_data, **kwargs):
    patch_data([("q1", "#### 42"), ("q2", "#### 7")])
    llm = FakeLLM(lambda p, j: "42")
    load_calls = []

    def fake_load(model_path, **kw):
        load_calls.append((model_path, kw))
        return llm, StubTokenizer()

    monkeypatch.setattr(runner, "load_model", fake_load)
    adapter = fake_adapter(name="checkpoint-500")
    out = runner.evaluate(
        ["Qwen/Qwen3-1.7B"], [_CFG], output_dir=str(tmp_path / "res"), lora_path=adapter, **kwargs
    )
    with open(out) as f:
        return json.load(f), llm, load_calls, adapter


class TestEvaluateWithLora:
    def test_lora_request_reaches_llm_generate(self, monkeypatch, tmp_path, fake_vllm, fake_adapter, patch_data):
        state, llm, load_calls, adapter = _run_lora_eval(monkeypatch, tmp_path, fake_adapter, patch_data)
        assert llm.calls, "generate was never called"
        for call in llm.calls:
            req = call["kwargs"]["lora_request"]
            assert isinstance(req, FakeLoRARequest)
            assert req.lora_path == os.path.abspath(adapter)
        assert load_calls[0][1]["enable_lora"] is True
        assert load_calls[0][1]["max_lora_rank"] == 64

    def test_manifest_and_results_carry_adapter(self, monkeypatch, tmp_path, fake_vllm, fake_adapter, patch_data):
        state, _, _, adapter = _run_lora_eval(monkeypatch, tmp_path, fake_adapter, patch_data, max_lora_rank=16)
        lora = state["manifest"]["lora"]
        ident = _adapter_identity(adapter)
        assert lora["path"] == ident["path"]
        assert lora["weights_sha256"] == ident["weights_sha256"]
        assert lora["max_lora_rank"] == 16
        (model_key,) = state["results"].keys()
        assert model_key == f"Qwen/Qwen3-1.7B::lora={ident['path']}"
        assert state["results"][model_key]["t"]["score"] == 0.5

    def test_rank_above_max_fails_before_load(self, monkeypatch, tmp_path, fake_adapter):
        monkeypatch.setattr(runner, "load_model", lambda *a, **k: pytest.fail("loaded model"))
        with pytest.raises(ValueError, match="max_lora_rank"):
            runner.evaluate(["m"], [_CFG], output_dir=str(tmp_path), lora_path=fake_adapter(rank=128))

    def test_multiple_models_rejected(self, tmp_path, fake_adapter):
        with pytest.raises(ValueError, match="single base model"):
            runner.evaluate(["m1", "m2"], [_CFG], output_dir=str(tmp_path), lora_path=fake_adapter())

    def test_hf_backend_passes_lora_path(self, monkeypatch, tmp_path, fake_adapter, patch_data):
        from eval_anything.models import loader_hf
        patch_data([("q1", "#### 42")])
        seen = {}

        def fake_load_hf(model_path, device="cuda", lora_path=None):
            seen["lora_path"] = lora_path
            return object(), StubTokenizer()

        monkeypatch.setattr(loader_hf, "load_model_hf", fake_load_hf)
        monkeypatch.setattr(
            "eval_anything.utils.generation_hf.batched_generate_hf",
            lambda model, tok, prompts, **kw: [
                GenerationResult(text=["42"], token_count=1, truncated=False) for _ in prompts
            ],
        )
        adapter = fake_adapter()
        runner.evaluate(["m"], [_CFG], output_dir=str(tmp_path / "r"), backend="hf", device="cpu",
                        lora_path=adapter)
        assert seen["lora_path"] == os.path.abspath(adapter)


class TestQuickEvalLora:
    def test_hf_model_with_lora_path_rejected(self, fake_adapter):
        class FakeHF:
            pass

        with pytest.raises(ValueError, match="PeftModel"):
            runner.quick_eval(FakeHF(), tokenizer=StubTokenizer(), eval_configs=[_CFG], lora_path=fake_adapter())

    def test_vllm_lora_request_reaches_generate(self, fake_vllm, fake_adapter, patch_data):
        patch_data([("q1", "#### 42")])
        llm = FakeLLM()
        adapter = fake_adapter()
        runner.quick_eval(llm, eval_configs=[_CFG], lora_path=adapter)
        assert llm.calls[0]["kwargs"]["lora_request"].lora_path == os.path.abspath(adapter)
