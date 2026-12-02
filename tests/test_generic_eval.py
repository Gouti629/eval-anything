"""Tests for GenericEval — config validation, ARC normalization, scoring dispatch, safe filter."""
import json

import pytest

from eval_anything.evals.generic import (
    ConfigError,
    GenericEval,
    _extract_func_name,
    _safe_eval_filter,
    _transform_livecodebench_tests,
    config_fingerprint,
    validate_config,
)


class TestValidateConfig:
    def test_valid_config(self):
        cfg = {
            "name": "test",
            "dataset": "test/test",
            "question_field": "q",
            "answer_field": "a",
        }
        assert validate_config(cfg) == []

    def test_missing_required(self):
        cfg = {"name": "test"}
        errors = validate_config(cfg)
        assert len(errors) > 0
        assert "Missing required" in errors[0]

    def test_invalid_scorer(self):
        cfg = {
            "name": "test",
            "dataset": "test/test",
            "question_field": "q",
            "answer_field": "a",
            "scorer": "nonexistent",
        }
        errors = validate_config(cfg)
        assert any("Unknown scorer" in e for e in errors)

    def test_invalid_formatter(self):
        cfg = {
            "name": "test",
            "dataset": "test/test",
            "question_field": "q",
            "answer_field": "a",
            "formatter": "nonexistent",
        }
        errors = validate_config(cfg)
        assert any("Unknown formatter" in e for e in errors)

    def test_mc_without_choices_field(self):
        cfg = {
            "name": "test",
            "dataset": "test/test",
            "question_field": "q",
            "answer_field": "a",
            "formatter": "multiple_choice",
        }
        errors = validate_config(cfg)
        assert any("choices_field" in e for e in errors)

    def test_constructor_raises_on_invalid(self):
        with pytest.raises(ConfigError):
            GenericEval({"name": "bad"})


class TestConfigFingerprint:
    def test_same_config_same_fingerprint(self):
        cfg = {
            "name": "test", "dataset": "ds", "question_field": "q",
            "answer_field": "a", "scorer": "exact_match",
        }
        gen = {"batch_size": 8, "max_new_tokens": 512, "temperature": 0.0}
        fp1 = config_fingerprint(cfg, gen)
        fp2 = config_fingerprint(cfg, gen)
        assert fp1 == fp2

    def test_different_scorer_different_fingerprint(self):
        gen = {"batch_size": 8}
        cfg1 = {"dataset": "ds", "scorer": "exact_match"}
        cfg2 = {"dataset": "ds", "scorer": "letter_match"}
        assert config_fingerprint(cfg1, gen) != config_fingerprint(cfg2, gen)

    def test_different_gen_params(self):
        cfg = {"dataset": "ds"}
        assert config_fingerprint(cfg, {"batch_size": 8}) != config_fingerprint(cfg, {"batch_size": 16})

    def test_different_question_field_different_fingerprint(self):
        gen = {"batch_size": 8}
        cfg1 = {"dataset": "ds", "question_field": "q1"}
        cfg2 = {"dataset": "ds", "question_field": "q2"}
        assert config_fingerprint(cfg1, gen) != config_fingerprint(cfg2, gen)

    def test_different_answer_field_different_fingerprint(self):
        gen = {"batch_size": 8}
        cfg1 = {"dataset": "ds", "answer_field": "a1"}
        cfg2 = {"dataset": "ds", "answer_field": "a2"}
        assert config_fingerprint(cfg1, gen) != config_fingerprint(cfg2, gen)

    def test_different_choices_field_different_fingerprint(self):
        gen = {"batch_size": 8}
        cfg1 = {"dataset": "ds", "choices_field": "c1"}
        cfg2 = {"dataset": "ds", "choices_field": "c2"}
        assert config_fingerprint(cfg1, gen) != config_fingerprint(cfg2, gen)

    def test_different_filter_different_fingerprint(self):
        gen = {"batch_size": 8}
        cfg1 = {"dataset": "ds", "filter": "x > 5"}
        cfg2 = {"dataset": "ds", "filter": "x > 10"}
        assert config_fingerprint(cfg1, gen) != config_fingerprint(cfg2, gen)


class TestScoreDispatch:
    def _make_eval(self, scorer, **extra):
        cfg = {
            "name": "test",
            "dataset": "test/test",
            "question_field": "q",
            "answer_field": "a",
            "scorer": scorer,
            **extra,
        }
        return GenericEval(cfg)

    def test_code_exec_preserves_list(self):
        """The critical MBPP bug — ground_truth list must reach code_exec as list."""
        ev = self._make_eval("code_exec")
        gt = ["assert 1 + 1 == 2"]
        # score() should NOT str() the list before passing to code_exec
        score, info = ev.score("x = 1", gt)
        # The code is wrong but the point is it doesn't crash with a stringified list
        assert isinstance(score, float)

    def test_code_exec_correct(self):
        ev = self._make_eval("code_exec")
        code = "```python\ndef f(x): return x + 1\n```"
        gt = ["assert f(1) == 2", "assert f(0) == 1"]
        score, _ = ev.score(code, gt)
        assert score == 1.0

    def test_number_extract_with_delimiter(self):
        ev = self._make_eval("number_extract", delimiter="####")
        score, _ = ev.score("reasoning #### 42", "#### 42")
        assert score == 1.0

    def test_letter_match_dispatch(self):
        ev = self._make_eval("letter_match")
        score, info = ev.score("The answer is C", "C")
        assert score == 1.0


class TestArcNormalization:
    def test_dict_choices_normalized(self):
        cfg = {
            "name": "arc",
            "dataset": "test/test",
            "question_field": "question",
            "answer_field": "answerKey",
            "formatter": "multiple_choice",
            "choices_field": "choices",
        }
        ev = GenericEval(cfg)
        raw = {
            "question": "What is 1+1?",
            "answerKey": "B",
            "choices": {
                "label": ["A", "B", "C", "D"],
                "text": ["1", "2", "3", "4"],
            },
        }
        entry = ev._normalize_row(raw, 0)
        assert entry["_raw"]["_choices_normalized"] == [
            ("A", "1"), ("B", "2"), ("C", "3"), ("D", "4"),
        ]
        assert entry["example_id"].startswith("arc_0_")
        assert entry["ground_truth"] == "B"

    def test_list_choices_normalized(self):
        cfg = {
            "name": "test",
            "dataset": "test/test",
            "question_field": "q",
            "answer_field": "a",
            "formatter": "multiple_choice",
            "choices_field": "choices",
        }
        ev = GenericEval(cfg)
        raw = {"q": "What?", "a": "B", "choices": ["cat", "dog", "fish", "bird"]}
        entry = ev._normalize_row(raw, 0)
        choices = entry["_raw"]["_choices_normalized"]
        assert choices[0] == ("A", "cat")
        assert choices[1] == ("B", "dog")

    def test_missing_field_raises(self):
        cfg = {
            "name": "test",
            "dataset": "test/test",
            "question_field": "nonexistent",
            "answer_field": "a",
        }
        ev = GenericEval(cfg)
        with pytest.raises(ConfigError, match="field extraction failed"):
            ev._normalize_row({"a": "x"}, 0)

class TestSafeFilter:
    def test_simple_comparison(self):
        assert _safe_eval_filter("x > 5", {"x": 10}) is True
        assert _safe_eval_filter("x > 5", {"x": 3}) is False

    def test_chained_comparison(self):
        assert _safe_eval_filter("x >= 11 and x <= 510", {"x": 100, "task_id": 100}) is True
        assert _safe_eval_filter("x >= 11 and x <= 510", {"x": 5, "task_id": 5}) is False

    def test_mbpp_filter(self):
        assert _safe_eval_filter("task_id >= 11 and task_id <= 510", {"task_id": 100}) is True
        assert _safe_eval_filter("task_id >= 11 and task_id <= 510", {"task_id": 5}) is False

    def test_equality(self):
        assert _safe_eval_filter("name == 'test'", {"name": "test"}) is True
        assert _safe_eval_filter("name == 'test'", {"name": "other"}) is False

    def test_in_operator(self):
        assert _safe_eval_filter("x in [1, 2, 3]", {"x": 2}) is True
        assert _safe_eval_filter("x in [1, 2, 3]", {"x": 5}) is False

    def test_not_operator(self):
        assert _safe_eval_filter("not x > 5", {"x": 3}) is True

    def test_rejects_function_calls(self):
        with pytest.raises(ConfigError, match="Unsupported"):
            _safe_eval_filter("__import__('os').system('echo pwned')", {})

    def test_rejects_attribute_access(self):
        with pytest.raises(ConfigError, match="Unsupported"):
            _safe_eval_filter("x.__class__", {"x": 1})

    def test_unknown_field_raises(self):
        with pytest.raises(ConfigError, match="unknown field"):
            _safe_eval_filter("nonexistent > 5", {"x": 1})

    def test_syntax_error_raises(self):
        with pytest.raises(ConfigError, match="Invalid filter"):
            _safe_eval_filter("x >>> 5", {"x": 1})


class TestAnswerTransformValidation:
    def test_valid_transform_accepted(self):
        cfg = {
            "name": "test", "dataset": "d", "question_field": "q",
            "answer_field": "a", "answer_transform": "livecodebench_tests",
            "scorer": "code_exec", "formatter": "code_completion",
        }
        assert validate_config(cfg) == []

    def test_unknown_transform_rejected(self):
        cfg = {
            "name": "test", "dataset": "d", "question_field": "q",
            "answer_field": "a", "answer_transform": "nonexistent",
        }
        errors = validate_config(cfg)
        assert any("Unknown answer_transform" in e for e in errors)

    def test_transform_changes_fingerprint(self):
        gen = {"batch_size": 8}
        cfg1 = {"dataset": "d", "answer_transform": None}
        cfg2 = {"dataset": "d", "answer_transform": "livecodebench_tests"}
        assert config_fingerprint(cfg1, gen) != config_fingerprint(cfg2, gen)


class TestLiveCodeBenchTransform:
    def test_func_name_style(self):
        verification = json.dumps({
            "test_cases": [
                {"input": "[1, 2, 3]", "output": "6", "func_name": "sum_list"},
            ]
        })
        result = _transform_livecodebench_tests(verification)
        assert len(result) == 1
        assert result[0] == "assert sum_list([1, 2, 3]) == 6"

    def test_default_func_name(self):
        verification = json.dumps({
            "test_cases": [
                {"input": "5", "output": "25"},
            ]
        })
        result = _transform_livecodebench_tests(verification)
        assert result[0] == "assert solution(5) == 25"

    def test_stdin_style(self):
        verification = json.dumps({
            "test_cases": [
                {"input": "hello", "output": "HELLO", "testtype": "stdin"},
            ]
        })
        result = _transform_livecodebench_tests(verification)
        assert len(result) == 1
        code = result[0]
        assert "sys.stdin" in code
        assert "main()" in code
        assert "HELLO" in code

    def test_multiple_cases(self):
        verification = json.dumps({
            "test_cases": [
                {"input": "1", "output": "1", "func_name": "f"},
                {"input": "2", "output": "4", "func_name": "f"},
            ]
        })
        result = _transform_livecodebench_tests(verification)
        assert len(result) == 2

    def test_dict_input_without_wrapper(self):
        verification = json.dumps([
            {"input": "3", "output": "9", "func_name": "sq"},
        ])
        result = _transform_livecodebench_tests(verification)
        assert result[0] == "assert sq(3) == 9"

    def test_output_is_valid_python(self):
        verification = json.dumps({
            "test_cases": [
                {"input": "[1, 2]", "output": "3", "func_name": "add"},
            ]
        })
        result = _transform_livecodebench_tests(verification)
        for line in result:
            compile(line, "<test>", "exec")

    def test_normalize_row_applies_transform(self):
        cfg = {
            "name": "lcb", "dataset": "d", "question_field": "q",
            "answer_field": "a", "answer_transform": "livecodebench_tests",
            "scorer": "code_exec", "formatter": "code_completion",
        }
        ev = GenericEval(cfg)
        verification = json.dumps({
            "test_cases": [{"input": "1", "output": "2", "func_name": "f"}]
        })
        row = {"q": "Write f", "a": verification}
        entry = ev._normalize_row(row, 0)
        assert isinstance(entry["ground_truth"], list)
        assert entry["ground_truth"][0] == "assert f(1) == 2"


class TestExtractFuncName:
    def test_from_assert_list(self):
        gt = ["assert remove_dirty_chars('abc', 'a') == 'bc'"]
        assert _extract_func_name(gt) == "remove_dirty_chars"

    def test_from_string(self):
        assert _extract_func_name("assert f(1) == 2") == "f"

    def test_no_assert_returns_none(self):
        assert _extract_func_name("print('hello')") is None

    def test_empty_list(self):
        assert _extract_func_name([]) is None

    def test_first_match_wins(self):
        gt = ["assert add(1,2) == 3", "assert add(0,0) == 0"]
        assert _extract_func_name(gt) == "add"


class TestCodeCompletionFuncNamePrompt:
    def _make_eval(self, **extra):
        cfg = {
            "name": "test", "dataset": "d", "question_field": "q",
            "answer_field": "a", "scorer": "code_exec",
            "formatter": "code_completion",
            "system_prompt": "Write a Python function.",
            **extra,
        }
        return GenericEval(cfg)

    def _dummy_tokenizer(self):
        class Tok:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "\n".join(m["content"] for m in messages) + "\nassistant:"
        return Tok()

    def test_func_name_appended_to_prompt(self):
        ev = self._make_eval()
        example = {
            "question": "Write a function to add two numbers.",
            "ground_truth": ["assert add(1, 2) == 3"],
            "_raw": {},
        }
        prompt = ev.format_prompt(example, self._dummy_tokenizer())
        assert "`add`" in prompt

    def test_no_func_name_when_prepend_prompt(self):
        ev = self._make_eval(prepend_prompt=True)
        example = {
            "question": "def add(a, b):",
            "ground_truth": ["assert add(1, 2) == 3"],
            "_raw": {},
        }
        prompt = ev.format_prompt(example, self._dummy_tokenizer())
        assert "should be named" not in prompt

    def test_no_func_name_when_not_extractable(self):
        ev = self._make_eval()
        example = {
            "question": "Write something.",
            "ground_truth": "print('hello')",
            "_raw": {},
        }
        prompt = ev.format_prompt(example, self._dummy_tokenizer())
        assert "should be named" not in prompt


class TestExampleId:
    def test_example_id_has_content_hash(self):
        cfg = {
            "name": "t",
            "dataset": "d",
            "question_field": "q",
            "answer_field": "a",
        }
        ev = GenericEval(cfg)
        e1 = ev._normalize_row({"q": "hello", "a": "world"}, 0)
        e2 = ev._normalize_row({"q": "different", "a": "data"}, 0)
        assert e1["example_id"] != e2["example_id"]


class TestFewShotConfig:
    def test_few_shot_stored(self):
        cfg = {
            "name": "t", "dataset": "d", "question_field": "q",
            "answer_field": "a", "few_shot": 5, "few_shot_split": "validation",
            "few_shot_seed": 123,
        }
        ev = GenericEval(cfg)
        assert ev.few_shot == 5
        assert ev.few_shot_split == "validation"
        assert ev.few_shot_seed == 123

    def test_few_shot_defaults(self):
        cfg = {"name": "t", "dataset": "d", "question_field": "q", "answer_field": "a"}
        ev = GenericEval(cfg)
        assert ev.few_shot is None
        assert ev.few_shot_split == "train"
        assert ev.few_shot_seed == 42

    def test_zero_few_shot_returns_empty(self):
        cfg = {
            "name": "t", "dataset": "d", "question_field": "q",
            "answer_field": "a", "few_shot": 0,
        }
        ev = GenericEval(cfg)
        assert ev._get_few_shot_examples() == []


class TestFewShotFingerprint:
    def test_few_shot_changes_fingerprint(self):
        gen = {"batch_size": 8}
        cfg1 = {"dataset": "d", "few_shot": None}
        cfg2 = {"dataset": "d", "few_shot": 5}
        assert config_fingerprint(cfg1, gen) != config_fingerprint(cfg2, gen)

    def test_few_shot_seed_changes_fingerprint(self):
        gen = {"batch_size": 8}
        cfg1 = {"dataset": "d", "few_shot": 5, "few_shot_seed": 42}
        cfg2 = {"dataset": "d", "few_shot": 5, "few_shot_seed": 99}
        assert config_fingerprint(cfg1, gen) != config_fingerprint(cfg2, gen)


class TestFewShotFormatPrompt:
    def _make_eval_with_shots(self, few_shot_examples):
        cfg = {
            "name": "t", "dataset": "d", "question_field": "q",
            "answer_field": "a", "system_prompt": "Solve it.",
        }
        ev = GenericEval(cfg)
        ev._few_shot_examples = few_shot_examples
        return ev

    def _dummy_tokenizer(self):
        class Tok:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        return Tok()

    def test_few_shot_in_prompt(self):
        ev = self._make_eval_with_shots([
            {"question": "What is 1+1?", "answer": "2"},
            {"question": "What is 2+2?", "answer": "4"},
        ])
        example = {"question": "What is 3+3?", "ground_truth": "6", "_raw": {}}
        prompt = ev.format_prompt(example, self._dummy_tokenizer())
        assert "What is 1+1?" in prompt
        assert "assistant: 2" in prompt
        assert "What is 2+2?" in prompt
        assert "assistant: 4" in prompt
        assert "What is 3+3?" in prompt

    def test_no_few_shot_when_empty(self):
        ev = self._make_eval_with_shots([])
        example = {"question": "What is 3+3?", "ground_truth": "6", "_raw": {}}
        prompt = ev.format_prompt(example, self._dummy_tokenizer())
        assert prompt.count("user:") == 1

    def test_system_prompt_before_few_shot(self):
        ev = self._make_eval_with_shots([
            {"question": "Q1", "answer": "A1"},
        ])
        example = {"question": "Q2", "ground_truth": "A2", "_raw": {}}
        prompt = ev.format_prompt(example, self._dummy_tokenizer())
        sys_pos = prompt.index("Solve it.")
        fs_pos = prompt.index("Q1")
        actual_pos = prompt.index("Q2")
        assert sys_pos < fs_pos < actual_pos


class TestThinkSuppressionPatterns:
    def _make_eval(self, think=False):
        cfg = {
            "name": "t", "dataset": "d",
            "question_field": "q", "answer_field": "a",
        }
        return GenericEval(cfg, think=think)

    def _dummy_tokenizer(self, template):
        class Tok:
            def __init__(self, tpl):
                self._tpl = tpl
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return self._tpl
        return Tok(template)

    def test_qwen_pattern_suppressed(self):
        ev = self._make_eval(think=False)
        tok = self._dummy_tokenizer("<|im_start|>assistant\n<think>\nreasoning")
        example = {"question": "x", "ground_truth": "y", "_raw": {}}
        prompt = ev.format_prompt(example, tok)
        assert "<think>" not in prompt
        assert "<|im_start|>assistant\n" in prompt

    def test_llama_pattern_suppressed(self):
        ev = self._make_eval(think=False)
        tok = self._dummy_tokenizer("<|start_header_id|>assistant<|end_header_id|>\n\n<think>\nreasoning")
        example = {"question": "x", "ground_truth": "y", "_raw": {}}
        prompt = ev.format_prompt(example, tok)
        assert "<think>" not in prompt

    def test_gemma_pattern_suppressed(self):
        ev = self._make_eval(think=False)
        tok = self._dummy_tokenizer("<start_of_turn>model\n<think>\nreasoning")
        example = {"question": "x", "ground_truth": "y", "_raw": {}}
        prompt = ev.format_prompt(example, tok)
        assert "<think>" not in prompt

    def test_think_enabled_keeps_token(self):
        ev = self._make_eval(think=True)
        tok = self._dummy_tokenizer("<|im_start|>assistant\n<think>\nreasoning")
        example = {"question": "x", "ground_truth": "y", "_raw": {}}
        prompt = ev.format_prompt(example, tok)
        assert "<think>" in prompt


class Qwen3StubTokenizer:
    """Records kwargs and renders the tail of Qwen3's chat template.

    Qwen3 appends an empty think block only when ``enable_thinking`` is
    explicitly False; it never emits a dangling ``assistant\\n<think>\\n``.
    """

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.calls.append({"tokenize": tokenize, "add_generation_prompt": add_generation_prompt, **kwargs})
        out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
            if kwargs.get("enable_thinking") is False:
                out += "<think>\n\n</think>\n\n"
        return out


class TestQwen3EnableThinking:
    def _make_eval(self, think):
        cfg = {"name": "t", "dataset": "d", "question_field": "q", "answer_field": "a",
               "system_prompt": "Be brief."}
        return GenericEval(cfg, think=think)

    def _example(self):
        return {"question": "What is 1+1?", "ground_truth": "2", "_raw": {}}

    def test_think_off_passes_kwarg_and_keeps_empty_think_block(self):
        tok = Qwen3StubTokenizer()
        prompt = self._make_eval(think=False).format_prompt(self._example(), tok)
        assert tok.calls[-1]["enable_thinking"] is False
        assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_think_on_passes_kwarg_and_has_bare_assistant_turn(self):
        tok = Qwen3StubTokenizer()
        prompt = self._make_eval(think=True).format_prompt(self._example(), tok)
        assert tok.calls[-1]["enable_thinking"] is True
        assert prompt.endswith("<|im_start|>assistant\n")
        assert "<think>" not in prompt

    def test_think_off_suppression_does_not_mangle_closed_block(self):
        """The legacy pattern '<|im_start|>assistant\\n<think>\\n' is a prefix of
        Qwen3's non-thinking suffix; it must not be rewritten into a stray </think>."""
        tok = Qwen3StubTokenizer()
        prompt = self._make_eval(think=False).format_prompt(self._example(), tok)
        assert "<|im_start|>assistant\n\n</think>" not in prompt
        assert prompt.count("<think>") == prompt.count("</think>") == 1

    def test_legacy_tokenizer_without_kwargs_still_uses_chat_template(self):
        class LegacyTok:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "CHAT:" + messages[-1]["content"] + "<|im_start|>assistant\n<think>\n"

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the plain-format fallback warns; it must not trigger
            prompt = self._make_eval(think=False).format_prompt(self._example(), LegacyTok())
        assert prompt.startswith("CHAT:")
        assert prompt.endswith("<|im_start|>assistant\n")

    def test_unrelated_type_error_still_falls_back(self):
        class BrokenTok:
            def apply_chat_template(self, *a, **kw):
                raise TypeError("something else entirely")

        with pytest.warns(UserWarning, match="apply_chat_template failed"):
            prompt = self._make_eval(think=False).format_prompt(self._example(), BrokenTok())
        assert prompt.endswith("assistant: ")

    def test_open_think_still_suppressed_for_other_families(self):
        class AlwaysThinkTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
                return "<|start_header_id|>assistant<|end_header_id|>\n\n<think>\n"

        prompt = self._make_eval(think=False).format_prompt(self._example(), AlwaysThinkTok())
        assert "<think>" not in prompt


class TestSamplesPerPromptConfig:
    _BASE = {"name": "t", "dataset": "d", "question_field": "q", "answer_field": "a"}

    def test_valid_value_accepted(self):
        assert validate_config({**self._BASE, "samples_per_prompt": 4}) == []

    @pytest.mark.parametrize("bad", [0, -1, 2.5, "4", True])
    def test_invalid_values_rejected(self, bad):
        errors = validate_config({**self._BASE, "samples_per_prompt": bad})
        assert any("samples_per_prompt" in e for e in errors)

    def test_rejected_for_code_exec(self):
        errors = validate_config({**self._BASE, "scorer": "code_exec", "samples_per_prompt": 4})
        assert any("pass_k" in e for e in errors)

    def test_override_changes_config_fingerprint(self):
        fp1 = config_fingerprint({**self._BASE}, {"temperature": 1.0})
        fp2 = config_fingerprint({**self._BASE, "samples_per_prompt": 4}, {"temperature": 1.0})
        assert fp1 != fp2

    def test_stored_on_eval(self):
        assert GenericEval({**self._BASE, "samples_per_prompt": 3}).samples_per_prompt == 3
        assert GenericEval({**self._BASE}).samples_per_prompt is None


class TestAnswerTransformRegistry:
    def test_livecodebench_transform_stdin(self):
        raw = [{"input": "5", "output": "10", "testtype": "stdin"}]
        result = _transform_livecodebench_tests(raw)
        assert len(result) == 1
        assert "sys.stdin" in result[0]
        assert "assert" in result[0]

    def test_livecodebench_transform_func(self):
        raw = [{"input": "5", "output": "10", "func_name": "solve"}]
        result = _transform_livecodebench_tests(raw)
        assert "solve(5)" in result[0]

    def test_livecodebench_from_json_string(self):
        import json
        raw = json.dumps([{"input": "1", "output": "2"}])
        result = _transform_livecodebench_tests(raw)
        assert len(result) == 1
