"""mean@k sampling, seed/top_p plumbing, and batch_size handling. CPU-only."""
import json
import sys
from unittest.mock import patch

import pytest

from eval_anything import runner
from eval_anything.evals.generic import GenericEval
from eval_anything.runner import (
    _resolve_batch_size,
    _run_fingerprint,
    _score_batch,
)
from eval_anything.utils.generation import GenerationResult
from tests.conftest import FakeLLM, StubTokenizer

_CFG = {"name": "t", "dataset": "d", "question_field": "q", "answer_field": "a",
        "scorer": "number_extract", "delimiter": "####"}
_CODE_CFG = {"name": "c", "dataset": "d", "question_field": "q", "answer_field": "a", "scorer": "code_exec"}


def _run_eval(monkeypatch, tmp_path, pairs, responder, patch_data, cfgs=None, **kwargs):
    patch_data(pairs)
    llm = FakeLLM(responder)
    monkeypatch.setattr(runner, "load_model", lambda *a, **k: (llm, StubTokenizer()))
    out = runner.evaluate(["m"], cfgs or [_CFG], output_dir=str(tmp_path / "res"), **kwargs)
    with open(out) as f:
        return json.load(f), llm


class TestScoreBatchMeanAtK:
    def _eval(self):
        return GenericEval(_CFG)

    def _example(self, ev):
        return ev._normalize_row({"q": "q", "a": "#### 42"}, 0)

    def test_example_score_is_mean(self):
        ev = self._eval()
        ex = self._example(ev)
        gen = GenerationResult(text=["42", "41", "42", "0"], token_count=4, truncated=False,
                               sample_truncated=[False, False, False, True])
        (rec,) = _score_batch(ev, [0], [ex], [gen], use_pass_k=False, pass_k_val=None, mean_k=4)
        assert rec["score"] == pytest.approx(0.5)
        assert rec["sample_scores"] == [1.0, 0.0, 1.0, 0.0]
        assert [s["truncated"] for s in rec["samples"]] == [False, False, False, True]
        assert rec["status"] == "ok"

    def test_all_wrong_is_incorrect(self):
        ev = self._eval()
        gen = GenerationResult(text=["1", "2"], token_count=2, truncated=False)
        (rec,) = _score_batch(ev, [0], [self._example(ev)], [gen], False, None, mean_k=2)
        assert rec["score"] == 0.0
        assert rec["status"] == "incorrect"

    def test_sample_text_stored_in_full(self):
        ev = self._eval()
        long_text = "x" * 5000 + " 42"
        gen = GenerationResult(text=[long_text, "42"], token_count=2, truncated=False)
        (rec,) = _score_batch(ev, [0], [self._example(ev)], [gen], False, None, mean_k=2)
        assert rec["samples"][0]["output"] == long_text

    def test_mean_k_1_keeps_legacy_record_shape(self):
        ev = self._eval()
        gen = GenerationResult(text=["42"], token_count=1, truncated=False)
        (rec,) = _score_batch(ev, [0], [self._example(ev)], [gen], False, None)
        assert "samples" not in rec and "sample_scores" not in rec
        assert rec["score"] == 1.0


class TestEvaluateMeanAtK:
    def test_mean_at_4_end_to_end(self, monkeypatch, tmp_path, fake_vllm, patch_data):
        # q1: samples 0,1 correct (2/4); q2: all correct (4/4) -> eval score 0.75
        def responder(prompt, j):
            if "q1" in prompt:
                return "#### 42" if j < 2 else "#### 0"
            return "#### 7"

        state, llm = _run_eval(monkeypatch, tmp_path, [("q1", "#### 42"), ("q2", "#### 7")], responder,
                               patch_data, samples_per_prompt=4, temperature=1.0, seed=0, top_p=0.95)
        res = state["results"]["m"]["t"]
        assert res["score"] == pytest.approx(0.75)
        assert res["metric"] == "mean@4"
        assert res["samples_per_prompt"] == 4
        ex1, ex2 = state["examples"]["m"]["t"]
        assert ex1["sample_scores"] == [1.0, 1.0, 0.0, 0.0]
        assert ex1["score"] == pytest.approx(0.5)
        assert len(ex2["samples"]) == 4

        params = llm.calls[0]["params"]
        assert params.n == 4
        assert params.seed == 0
        assert params.top_p == 0.95
        assert params.temperature == 1.0

        gen = state["manifest"]["generation"]
        assert (gen["samples_per_prompt"], gen["seed"], gen["top_p"]) == (4, 0, 0.95)

    def test_per_eval_yaml_override(self, monkeypatch, tmp_path, fake_vllm, patch_data):
        cfg = {**_CFG, "samples_per_prompt": 3}
        state, llm = _run_eval(monkeypatch, tmp_path, [("q1", "#### 42")], lambda p, j: "#### 42",
                               patch_data, cfgs=[cfg], temperature=0.7)
        assert llm.calls[0]["params"].n == 3
        assert state["results"]["m"]["t"]["metric"] == "mean@3"

    def test_default_is_single_greedy_sample(self, monkeypatch, tmp_path, fake_vllm, patch_data):
        state, llm = _run_eval(monkeypatch, tmp_path, [("q1", "#### 42")], lambda p, j: "#### 42", patch_data)
        params = llm.calls[0]["params"]
        assert params.n == 1 and params.temperature == 0.0 and params.top_p == 1.0
        assert "seed" not in params.kwargs
        res = state["results"]["m"]["t"]
        assert res["metric"] == "accuracy"
        assert "samples_per_prompt" not in res

    def test_greedy_with_multiple_samples_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="temperature > 0"):
            runner.evaluate(["m"], [_CFG], output_dir=str(tmp_path), samples_per_prompt=4)

    def test_greedy_with_yaml_samples_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="temperature > 0"):
            runner.evaluate(["m"], [{**_CFG, "samples_per_prompt": 2}], output_dir=str(tmp_path))

    def test_code_evals_unaffected_by_greedy_check(self):
        runner._validate_sampling([_CODE_CFG], 4, 0.0, 1.0)

    @pytest.mark.parametrize("bad", [0, -2])
    def test_invalid_samples_per_prompt(self, tmp_path, bad):
        with pytest.raises(ValueError, match="samples_per_prompt"):
            runner.evaluate(["m"], [_CFG], output_dir=str(tmp_path), samples_per_prompt=bad, temperature=1.0)

    @pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
    def test_invalid_top_p(self, tmp_path, bad):
        with pytest.raises(ValueError, match="top_p"):
            runner.evaluate(["m"], [_CFG], output_dir=str(tmp_path), top_p=bad)

    def test_code_eval_ignores_samples_per_prompt(self):
        ev = GenericEval(_CODE_CFG)
        assert runner._effective_samples_per_prompt(ev, 4) == 1
        assert runner._effective_samples_per_prompt(GenericEval(_CFG), 4) == 4


class TestFingerprintSampling:
    @pytest.mark.parametrize("key,a,b", [("samples_per_prompt", 1, 4), ("seed", None, 0), ("top_p", 1.0, 0.9)])
    def test_param_changes_fingerprint(self, key, a, b):
        base = {"temperature": 1.0, "samples_per_prompt": 1, "seed": None, "top_p": 1.0}
        fp1 = _run_fingerprint(["m"], [_CFG], {**base, key: a})
        fp2 = _run_fingerprint(["m"], [_CFG], {**base, key: b})
        assert fp1 != fp2

    def test_resume_does_not_mix_seeds(self, monkeypatch, tmp_path, fake_vllm, patch_data):
        """Interrupting a run and restarting it with another seed must start a fresh partial."""
        patch_data([("q1", "#### 42")])
        llm = FakeLLM(lambda p, j: "#### 42")
        monkeypatch.setattr(runner, "load_model", lambda *a, **k: (llm, StubTokenizer()))
        out_dir = tmp_path / "res"
        out_dir.mkdir()
        fp_seed0 = runner._run_fingerprint(
            ["m"], [_CFG], {
                "batch_size": 1024, "max_new_tokens": 512, "temperature": 1.0, "pass_k": None,
                "limit": None, "backend": "vllm", "auto_batch": False, "auto_tokens": False,
                "samples_per_prompt": 2, "seed": 0, "top_p": 1.0,
            }, think=False, adapter=None,
        )
        # A stale partial for seed=0 claiming a perfect score.
        (out_dir / f"{fp_seed0}.partial.json").write_text(json.dumps({
            "fingerprint": fp_seed0, "timestamp": "old", "results": {}, "examples": {}, "timing": {},
            "manifest": {}, "config": {},
        }))
        out = runner.evaluate(["m"], [_CFG], output_dir=str(out_dir), samples_per_prompt=2,
                              temperature=1.0, seed=1)
        assert (out_dir / f"{fp_seed0}.partial.json").exists(), "seed=1 run must not consume the seed=0 partial"
        with open(out) as f:
            assert json.load(f)["manifest"]["generation"]["seed"] == 1

        # Positive control: the matching seed=0 run does resume from (and then removes) that partial,
        # proving the fingerprint above is the one evaluate() really computes.
        runner.evaluate(["m"], [_CFG], output_dir=str(out_dir), samples_per_prompt=2,
                        temperature=1.0, seed=0)
        assert not (out_dir / f"{fp_seed0}.partial.json").exists()
        assert (out_dir / "old.json").exists(), "resumed run should keep the partial's timestamp"


class TestBatchSize:
    def test_resolve(self):
        assert _resolve_batch_size("default", "vllm") == 1024
        assert _resolve_batch_size("default", "hf") == 8
        assert _resolve_batch_size("all", "vllm") == "all"
        assert _resolve_batch_size(None, "vllm") is None
        assert _resolve_batch_size(16, "hf") == 16

    def test_auto_tokens_keeps_legacy_default_and_rejects_all(self):
        assert _resolve_batch_size("default", "vllm", auto_tokens=True) == 8
        assert _resolve_batch_size(32, "vllm", auto_tokens=True) == 32
        with pytest.raises(ValueError, match="auto-tuning"):
            _resolve_batch_size("all", "vllm", auto_tokens=True)

    def test_evaluate_all_with_auto_tokens_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="auto-tuning"):
            runner.evaluate(["m"], [_CFG], output_dir=str(tmp_path), batch_size="all", max_new_tokens=None)

    @pytest.mark.parametrize("bad", [0, -1, "many", 2.0, True])
    def test_resolve_rejects(self, bad):
        with pytest.raises(ValueError, match="batch_size"):
            _resolve_batch_size(bad, "vllm")

    def test_evaluate_rejects_zero(self, tmp_path):
        with pytest.raises(ValueError, match="batch_size must be >= 1"):
            runner.evaluate(["m"], [_CFG], output_dir=str(tmp_path), batch_size=0)

    def test_all_means_single_generate_call(self, monkeypatch, tmp_path, fake_vllm, patch_data):
        pairs = [(f"q{i}", "#### 1") for i in range(5)]
        state, llm = _run_eval(monkeypatch, tmp_path, pairs, lambda p, j: "#### 1", patch_data, batch_size="all")
        assert len(llm.calls) == 1
        assert len(llm.calls[0]["prompts"]) == 5
        assert state["results"]["m"]["t"]["score"] == 1.0
        assert state["timing"]["m"]["t"]["batch_size"] == 5

    def test_int_batches(self, monkeypatch, tmp_path, fake_vllm, patch_data):
        pairs = [(f"q{i}", "#### 1") for i in range(5)]
        _, llm = _run_eval(monkeypatch, tmp_path, pairs, lambda p, j: "#### 1", patch_data, batch_size=2)
        assert [len(c["prompts"]) for c in llm.calls] == [2, 2, 1]

    def test_vllm_default_is_large(self, monkeypatch, tmp_path, fake_vllm, patch_data):
        pairs = [(f"q{i}", "#### 1") for i in range(20)]
        state, llm = _run_eval(monkeypatch, tmp_path, pairs, lambda p, j: "#### 1", patch_data)
        assert len(llm.calls) == 1
        assert state["config"]["batch_size"] == 1024

    def test_quick_eval_all(self, fake_vllm, patch_data):
        patch_data([(f"q{i}", "#### 1") for i in range(4)])
        llm = FakeLLM(lambda p, j: "#### 1")
        res = runner.quick_eval(llm, eval_configs=[_CFG], batch_size="all")
        assert len(llm.calls) == 1
        assert res["t"]["score"] == 1.0


class TestQuickEvalMeanAtK:
    def test_mean_at_k(self, fake_vllm, patch_data, tmp_path):
        patch_data([("q1", "#### 42")])
        llm = FakeLLM(lambda p, j: "#### 42" if j == 0 else "#### 1")
        res = runner.quick_eval(llm, eval_configs=[_CFG], samples_per_prompt=4, temperature=1.0, seed=3,
                                top_p=0.8, output_dir=str(tmp_path))
        assert res["t"]["score"] == pytest.approx(0.25)
        assert res["t"]["metric"] == "mean@4"
        params = llm.calls[0]["params"]
        assert (params.n, params.seed, params.top_p) == (4, 3, 0.8)
        (saved,) = list(tmp_path.glob("quick_eval_*.json"))
        ex = json.loads(saved.read_text())["examples"]["t"][0]
        assert ex["sample_scores"] == [1.0, 0.0, 0.0, 0.0]
        assert ex["samples"][0]["output"] == "#### 42"

    def test_greedy_rejected(self, fake_vllm):
        with pytest.raises(ValueError, match="temperature > 0"):
            runner.quick_eval(FakeLLM(), eval_configs=[_CFG], samples_per_prompt=2)


class TestVllmSamplingParams:
    def test_seed_and_top_p(self, fake_vllm):
        from eval_anything.utils.generation import batched_generate
        llm = FakeLLM()
        batched_generate(llm, ["p"], temperature=1.0, num_return_sequences=2, top_p=0.9, seed=7)
        assert llm.calls[0]["params"].kwargs == {
            "max_tokens": 512, "temperature": 1.0, "n": 2, "top_p": 0.9, "seed": 7,
        }

    def test_sample_truncated_populated(self, fake_vllm):
        from types import SimpleNamespace

        from eval_anything.utils.generation import batched_generate

        class TruncLLM:
            def generate(self, prompts, params, **kw):
                return [SimpleNamespace(outputs=[
                    SimpleNamespace(text="a", token_ids=[1], finish_reason="stop"),
                    SimpleNamespace(text="b", token_ids=[1, 2], finish_reason="length"),
                ])]

        (res,) = batched_generate(TruncLLM(), ["p"], num_return_sequences=2)
        assert res.sample_truncated == [False, True]
        assert res.truncated is True
        assert res.token_count == 3


class TestHfSampling:
    def _fakes(self):
        import torch

        class Tok:
            padding_side = "right"
            pad_token_id = 0
            model_max_length = 4096

            def __call__(self, prompts, **kw):
                n = len(prompts)
                return {"input_ids": torch.ones((n, 3), dtype=torch.long),
                        "attention_mask": torch.ones((n, 3), dtype=torch.long)}

            def batch_decode(self, ids, skip_special_tokens=True):
                return ["out"] * ids.shape[0]

        class Model:
            device = "cpu"
            config = type("C", (), {"max_position_embeddings": 4096})()

            def __init__(self):
                self.kwargs = None

            def generate(self, input_ids, attention_mask, **kw):
                self.kwargs = kw
                n = input_ids.shape[0] * kw["num_return_sequences"]
                new = torch.randint(1, 100, (n, 2))
                return torch.cat([input_ids.repeat_interleave(kw["num_return_sequences"], 0), new], dim=1)

        return Tok(), Model()

    def test_top_p_and_seed(self):
        from eval_anything.utils.generation_hf import batched_generate_hf
        tok, model = self._fakes()
        res = batched_generate_hf(model, tok, ["a", "b"], max_new_tokens=2, temperature=0.7,
                                  num_return_sequences=2, top_p=0.9, seed=0)
        assert model.kwargs["top_p"] == 0.9 and model.kwargs["do_sample"] is True
        assert len(res) == 2 and len(res[0].text) == 2
        assert res[0].sample_truncated == [True, True]

    def test_seed_is_reproducible(self):
        from eval_anything.utils.generation_hf import batched_generate_hf
        tok, model = self._fakes()
        batched_generate_hf(model, tok, ["a"], temperature=1.0, seed=123)
        import torch
        first = torch.randint(0, 10**6, (1,)).item()
        batched_generate_hf(model, tok, ["a"], temperature=1.0, seed=123)
        assert torch.randint(0, 10**6, (1,)).item() == first

    def test_greedy_omits_top_p(self):
        from eval_anything.utils.generation_hf import batched_generate_hf
        tok, model = self._fakes()
        batched_generate_hf(model, tok, ["a"], top_p=0.5)
        assert "top_p" not in model.kwargs and model.kwargs["do_sample"] is False


class TestCliSamplingFlags:
    def _run(self, *extra):
        argv = ["eval-anything", "--model", "m", "--dataset", "d", "--question_field", "q",
                "--answer_field", "a", *extra]
        with patch("eval_anything.cli.evaluate") as mock_eval, patch.object(sys, "argv", argv):
            from eval_anything.cli import main
            main()
        return mock_eval.call_args.kwargs

    def test_defaults(self):
        kw = self._run()
        assert kw["batch_size"] == "default"
        assert (kw["samples_per_prompt"], kw["seed"], kw["top_p"]) == (1, None, 1.0)
        assert kw["lora_path"] is None and kw["max_lora_rank"] == 64

    def test_all_flags(self):
        kw = self._run("--batch_size", "all", "--samples_per_prompt", "4", "--temperature", "1.0",
                       "--seed", "0", "--top_p", "0.95", "--lora", "/ckpt", "--max_lora_rank", "32")
        assert kw["batch_size"] == "all"
        assert (kw["samples_per_prompt"], kw["seed"], kw["top_p"], kw["temperature"]) == (4, 0, 0.95, 1.0)
        assert kw["lora_path"] == "/ckpt" and kw["max_lora_rank"] == 32

    @pytest.mark.parametrize("value,expected", [("auto", None), ("16", 16)])
    def test_batch_size_values(self, value, expected):
        assert self._run("--batch_size", value)["batch_size"] == expected

    def test_bad_batch_size(self):
        with pytest.raises(SystemExit):
            self._run("--batch_size", "lots")

    def test_samples_without_temperature_rejected(self):
        with pytest.raises(SystemExit):
            self._run("--samples_per_prompt", "4")
