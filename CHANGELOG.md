# Changelog

## 0.2.0

### Fixed
- **Qwen3 thinking mode was not turned off.** `format_prompt` now passes `enable_thinking=<think>` to `apply_chat_template`. Qwen3's template only switches thinking off through this kwarg (it renders an empty `<think>\n\n</think>\n\n` block). It never emits the `assistant\n<think>\n` opener the suppression patterns look for, so evals with `--think` off actually ran in thinking mode. The suppression patterns still apply to other model families, but they now leave a think block alone when the template already closed it; before, they would have turned Qwen3's non-thinking suffix into a stray `</think>`. Tokenizer objects whose `apply_chat_template` takes no `**kwargs` are called without the kwarg.

- **Code evals always scored 0% under the bwrap sandbox.** The code was written to a temp file in `/tmp`, but the sandbox mounts an empty `--tmpfs /tmp`, so Python couldn't find the script and every program "failed". `--sandbox auto` picks bwrap whenever it's installed, and GitHub's `ubuntu-latest` image now ships it. The script is now bind-mounted read-only into the sandbox.
- **bwrap is checked before use.** It's probed once by running a real script with the exact command and limits real runs use. If the probe fails (e.g. Ubuntu 24.04+ AppArmor blocks user namespaces), `auto` falls back to unsandboxed execution with a warning, and an explicit `--sandbox bwrap` raises a clear error instead of scoring 0.
- **The bwrap sandbox now has the same rlimits as unsandboxed execution** (512 MB memory, 32 processes, 10 MB files). Before, a fork bomb inside bwrap ran unchecked until the timeout, and then for much longer.

### Added
- **LoRA adapters**: `--lora PATH` / `--max_lora_rank N` (`lora_path=`, `max_lora_rank=` in `evaluate`; `lora_path=` in `quick_eval`).
  - vLLM: `load_model(enable_lora=, max_lora_rank=)`, plus a `LoRARequest` passed to every `llm.generate`. Its int id is stable for a given adapter path and weights hash.
  - HF: the adapter is attached with `peft.PeftModel.from_pretrained`, with a clear error if `peft` is missing (new `[lora]` extra).
  - The adapter's absolute path and the SHA-256 of `adapter_model.safetensors` (or `.bin`) and `adapter_config.json` go into the run fingerprint and `manifest.lora`. Resume never mixes checkpoints, even ones overwritten in place.
  - An adapter rank above `max_lora_rank` is rejected before model load.
- **`math_verify` scorer**: the last `\boxed{}` is checked for equivalence with HuggingFace math-verify, with no last-number fallback. `delimiter` handles GSM8K-style ground truths. math-verify's signal/multiprocessing timeouts are disabled, so scoring works in the runner's worker thread and on Windows. New `[math]` extra (`math-verify>=0.8.0`, Python >= 3.10). A missing or too-old math-verify fails before the model is loaded.
- **mean@k sampling**: `--samples_per_prompt N` (also a `quick_eval` arg and a per-eval YAML key) for non-code evals. Example score = mean over samples; eval metric `mean@N`. Per-sample scores and full texts are stored. Needs `temperature > 0`.
- `--seed` and `--top_p` (`seed=`, `top_p=`) are passed to `SamplingParams` (HF: `torch.manual_seed` and `top_p`).
- `--batch_size all`: one generate call with every prompt of an eval.
- `GenerationResult.sample_truncated`: per-sample truncation flags (optional field, default `None`).
- `examples/math_boxed.yaml`: MATH-500 and GSM8K test with `\boxed{}` prompting and the `math_verify` scorer.
- `eval_anything.__version__`, recorded in `manifest.eval_anything_version`.

### Changed
- **The vLLM backend's default `batch_size` is now 1024** (was 8). The HF default stays 8. The new default value is `"default"`, which picks per backend. With `--max_new_tokens auto` the default stays 8, so auto-tuning behaves as before; `--batch_size all` with `--max_new_tokens auto` is rejected.
- The fingerprint now includes `samples_per_prompt`, `seed`, `top_p`, the adapter identity and any per-eval `samples_per_prompt`. Partial (`*.partial.json`) runs started with 0.1.0 therefore start over instead of resuming.
- `--scorer` choices now come from the scorer registry.
- LoRA runs key their results as `<model>::lora=<abs adapter path>`.

## 0.1.0

- Initial release.
