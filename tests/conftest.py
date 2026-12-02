"""Shared CPU-only fakes: a stand-in ``vllm`` package, LLM and tokenizer.

Nothing here needs a GPU, network access, or the real vLLM install.
"""
import sys
import types
from types import SimpleNamespace

import pytest


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.__dict__.update(kwargs)


class FakeLoRARequest:
    def __init__(self, lora_name, lora_int_id, lora_path):
        self.lora_name = lora_name
        self.lora_int_id = lora_int_id
        self.lora_path = lora_path


class FakeVllmLLM:
    """Records ``vllm.LLM(**kwargs)`` constructor calls."""

    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeVllmLLM.instances.append(self)

    def get_tokenizer(self):
        return StubTokenizer()


@pytest.fixture
def fake_vllm(monkeypatch):
    """Install a fake ``vllm`` package (SamplingParams, LLM, lora.request.LoRARequest)."""
    vllm_mod = types.ModuleType("vllm")
    vllm_mod.SamplingParams = FakeSamplingParams
    vllm_mod.LLM = FakeVllmLLM
    lora_mod = types.ModuleType("vllm.lora")
    request_mod = types.ModuleType("vllm.lora.request")
    request_mod.LoRARequest = FakeLoRARequest
    lora_mod.request = request_mod
    vllm_mod.lora = lora_mod
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.lora", lora_mod)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", request_mod)
    FakeVllmLLM.instances = []
    return vllm_mod


class StubTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return "\n".join(m["content"] for m in messages) + "\nassistant:"


class FakeLLM:
    """Minimal vLLM ``LLM`` stand-in for ``llm.generate(prompts, sampling_params, **kw)``.

    ``responder(prompt, sample_idx)`` returns the completion text.
    """

    def __init__(self, responder=None):
        self.responder = responder or (lambda prompt, j: "42")
        self.calls: list[dict] = []
        self.llm_engine = SimpleNamespace(model_config=SimpleNamespace(dtype="bfloat16"))

    def get_tokenizer(self):
        return StubTokenizer()

    def generate(self, prompts, sampling_params, **kwargs):
        self.calls.append({"prompts": list(prompts), "params": sampling_params, "kwargs": kwargs})
        n = getattr(sampling_params, "n", 1)
        outputs = []
        for p in prompts:
            samples = []
            for j in range(n):
                text = self.responder(p, j)
                samples.append(SimpleNamespace(text=text, token_ids=[0] * 3, finish_reason="stop"))
            outputs.append(SimpleNamespace(outputs=samples))
        return outputs


def make_rows(eval_obj, pairs):
    return [eval_obj._normalize_row({"q": q, "a": a}, i) for i, (q, a) in enumerate(pairs)]


@pytest.fixture
def patch_data(monkeypatch):
    """Replace dataset loading with in-memory rows: ``patch_data([(q, a), ...])``."""
    from eval_anything.evals.generic import GenericEval

    def _apply(pairs):
        monkeypatch.setattr(GenericEval, "load_data", lambda self: make_rows(self, pairs))

    return _apply


@pytest.fixture
def fake_adapter(tmp_path):
    """Create a fake PEFT adapter directory; ``fake_adapter(weights=b"...", rank=8)``."""
    import json

    def _make(weights=b"weights-v1", rank=8, name="adapter"):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        (d / "adapter_model.safetensors").write_bytes(weights)
        (d / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": 16}))
        return str(d)

    return _make
