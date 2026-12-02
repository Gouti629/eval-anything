"""Tests for the math_verify scorer.

Equivalence tests need the optional math-verify package (Python >= 3.10) and
are skipped without it; registration, ground-truth handling and dependency
checks run everywhere.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from eval_anything.evals.generic import GenericEval, validate_config
from eval_anything.rewards import scorers
from eval_anything.rewards.scorers import SCORERS, _math_verify_ground_truth

_BASE_CFG = {"name": "t", "dataset": "d", "question_field": "q", "answer_field": "a"}


class TestRegistration:
    def test_in_scorers(self):
        assert SCORERS["math_verify"] is scorers.math_verify

    def test_validate_config_accepts(self):
        assert validate_config({**_BASE_CFG, "scorer": "math_verify"}) == []

    def test_cli_accepts(self):
        from unittest.mock import patch

        from eval_anything.cli import main
        argv = ["eval-anything", "--model", "m", "--dataset", "d", "--question_field", "q",
                "--answer_field", "a", "--scorer", "math_verify"]
        with patch("eval_anything.cli.evaluate") as mock_eval, patch.object(sys, "argv", argv):
            main()
        assert mock_eval.call_args.kwargs["eval_configs"][0]["scorer"] == "math_verify"

    def test_extract_answer_uses_last_box(self):
        ev = GenericEval({**_BASE_CFG, "scorer": "math_verify"})
        assert ev.extract_answer("first \\boxed{1} then \\boxed{\\frac{\\sqrt{3}}{2}}") == "\\frac{\\sqrt{3}}{2}"


class TestGroundTruth:
    def test_gsm8k_delimiter_and_commas(self):
        assert _math_verify_ground_truth("She pays 10 * 100 = 1000.\n#### 1,000", "####") == "1000"

    def test_no_delimiter_passthrough(self):
        assert _math_verify_ground_truth("\\frac{14}{3}", None) == "\\frac{14}{3}"

    def test_delimiter_absent_from_gt_keeps_commas(self):
        assert _math_verify_ground_truth("(1, 2)", "####") == "(1, 2)"


class TestDependencyChecks:
    def test_missing_package_raises_clear_error(self, monkeypatch):
        monkeypatch.setattr(scorers, "_math_verify_fns", None)
        monkeypatch.setitem(sys.modules, "math_verify", None)
        with pytest.raises(ImportError, match=r"eval-anything\[math\]"):
            scorers.math_verify("\\boxed{1}", "1")

    def test_old_version_rejected(self, monkeypatch):
        import importlib.metadata
        import types

        fake = types.ModuleType("math_verify")
        fake.parse = fake.verify = lambda *a, **k: None
        monkeypatch.setattr(scorers, "_math_verify_fns", None)
        monkeypatch.setitem(sys.modules, "math_verify", fake)
        monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.7.0")
        with pytest.raises(ImportError, match="0.8.0"):
            scorers._load_math_verify()

    def test_evaluate_fails_before_model_load(self, monkeypatch, tmp_path):
        from eval_anything import runner

        def _boom(*a, **k):
            raise AssertionError("model must not be loaded when a scorer dependency is missing")

        monkeypatch.setattr(scorers, "_math_verify_fns", None)
        monkeypatch.setitem(sys.modules, "math_verify", None)
        monkeypatch.setattr(runner, "load_model", _boom)
        with pytest.raises(ImportError, match="math-verify"):
            runner.evaluate(["m"], [{**_BASE_CFG, "scorer": "math_verify"}], output_dir=str(tmp_path))


class TestEquivalence:
    @pytest.fixture(autouse=True)
    def _require_math_verify(self):
        pytest.importorskip("math_verify")

    @pytest.mark.parametrize("gt,pred", [("\\dfrac{1}{2}", "0.5"), ("0.5", "\\dfrac{1}{2}")])
    def test_fraction_vs_decimal(self, gt, pred):
        score, info = scorers.math_verify(f"So the answer is \\boxed{{{pred}}}.", gt)
        assert score == 1.0
        assert info["failure_type"] == "correct"

    def test_trailing_zero_decimal(self):
        assert scorers.math_verify("\\boxed{72.0}", "72")[0] == 1.0

    def test_gsm8k_ground_truth_with_delimiter(self):
        gt = "Natalia sold 48/2 = 24 clips in May.\n#### 1,000"
        score, info = scorers.math_verify("... so \\boxed{1000}", gt, delimiter="####")
        assert score == 1.0
        assert info["parsed"] == "1000"

    def test_no_box_scores_zero_without_number_fallback(self):
        score, info = scorers.math_verify("The answer is 72", "72")
        assert score == 0.0
        assert info["status"] == "missing"
        assert info["failure_type"] == "format_error"
        assert info["parsed"] is None

    def test_wrong_answer(self):
        score, info = scorers.math_verify("\\boxed{71}", "72")
        assert score == 0.0
        assert info["status"] == "parsed"
        assert info["failure_type"] == "wrong_answer"

    def test_nested_braces(self):
        out = "We get $\\boxed{\\frac{\\sqrt{3}}{2}}$."
        score, info = scorers.math_verify(out, "\\frac{\\sqrt{3}}{2}")
        assert info["parsed"] == "\\frac{\\sqrt{3}}{2}"
        assert score == 1.0
        assert scorers.math_verify(out, "\\frac{1}{2}")[0] == 0.0

    def test_last_box_wins(self):
        assert scorers.math_verify("\\boxed{5} wait, actually \\boxed{6}", "6")[0] == 1.0
        assert scorers.math_verify("\\boxed{5} wait, actually \\boxed{6}", "5")[0] == 0.0

    def test_think_block_stripped(self):
        out = "<think>maybe \\boxed{6}</think>Final: \\boxed{5}"
        assert scorers.math_verify(out, "5")[0] == 1.0
        assert scorers.math_verify(out, "6")[0] == 0.0

    def test_empty_output(self):
        score, info = scorers.math_verify("   ", "5")
        assert score == 0.0
        assert info["failure_type"] == "empty"

    def test_empty_box_is_parse_error(self):
        score, info = scorers.math_verify("\\boxed{}", "5")
        assert score == 0.0
        assert info["status"] == "parse_error"
        assert info["failure_type"] == "format_error"

    def test_text_answer(self):
        assert scorers.math_verify("\\boxed{\\text{(C)}}", "\\text{(C)}")[0] == 1.0

    def test_info_keys_match_other_scorers(self):
        _, info = scorers.math_verify("\\boxed{1}", "1")
        _, ref = scorers.boxed_latex("\\boxed{1}", "1")
        assert set(info) == set(ref) == {"parsed", "status", "failure_type"}

    def test_works_in_worker_thread(self):
        """The runner scores in a ThreadPoolExecutor; signal-based timeouts would break this."""
        with ThreadPoolExecutor(max_workers=1) as pool:
            score, info = pool.submit(scorers.math_verify, "\\boxed{\\dfrac{1}{2}}", "0.5").result()
        assert score == 1.0, info

    def test_generic_eval_dispatch_passes_delimiter(self):
        ev = GenericEval({**_BASE_CFG, "scorer": "math_verify", "delimiter": "####"})
        score, _ = ev.score("\\boxed{1000}", "work\n#### 1,000")
        assert score == 1.0
