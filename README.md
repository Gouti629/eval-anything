# eval-anything

Lightweight LLM evaluation harness with vLLM-accelerated inference, resumable runs, and a Python API for training-loop integration.

## Installation

```bash
pip install -e .              # HuggingFace backend (CPU/Mac/CUDA)
pip install -e ".[vllm]"      # + vLLM backend (CUDA required)
pip install -e ".[math]"      # + math-verify for the math_verify scorer (Python >= 3.10)
pip install -e ".[lora]"      # + peft, for LoRA adapters on the HF backend
pip install -e ".[test]"      # + test dependencies
```

## Quick start

```bash
# Run all built-in benchmarks with vLLM (default)
eval-anything --model Qwen/Qwen2.5-0.5B --eval_config default

# Use HuggingFace backend (no CUDA needed)
eval-anything --model Qwen/Qwen2.5-0.5B --eval_config default --backend hf --device cpu

# Single benchmark inline
eval-anything --model Qwen/Qwen2.5-0.5B \
  --dataset openai/gsm8k --config main --split test \
  --question_field question --answer_field answer \
  --scorer number_extract --delimiter "####"

# Auto-tune: given batch size, maximize token length from GPU memory
eval-anything --model Qwen/Qwen2.5-7B --eval_config default --batch_size 32 --max_new_tokens auto

# Auto-tune: given token length, maximize batch size from GPU memory
eval-anything --model Qwen/Qwen2.5-7B --eval_config default --max_new_tokens 2048 --batch_size auto

# Multi-GPU with tensor parallelism
eval-anything --model meta-llama/Llama-3-70B --eval_config default --tensor_parallel 4

# 5-shot prompting
eval-anything --model Qwen/Qwen2.5-0.5B --eval_config default --few_shot 5

# LoRA checkpoint on MATH-500 + GSM8K, mean@4 sampling, thinking off (the default)
eval-anything --model Qwen/Qwen3-1.7B --lora ./checkpoints/checkpoint-500 \
  --eval_config examples/math_boxed.yaml \
  --samples_per_prompt 4 --temperature 1.0 --seed 0

# Compare two result files
eval-anything --compare results/run1.json results/run2.json
```

## Python API

`quick_eval` accepts a pre-loaded model for use inside training loops:

```python
from eval_anything import quick_eval

# vLLM — tokenizer auto-extracted
results = quick_eval(model=llm, eval_configs="default", limit=50)

# HuggingFace
results = quick_eval(model=hf_model, tokenizer=tokenizer, eval_configs="default", limit=50)

# vLLM + LoRA adapter (create the LLM with enable_lora=True, max_lora_rank=...), mean@4
results = quick_eval(model=llm, eval_configs="examples/math_boxed.yaml", lora_path="ckpt/step-500",
                     samples_per_prompt=4, temperature=1.0, seed=0)

# Returns: {"gsm8k": {"score": 0.42, "n": 50, "correct": 21, "timing": {...}}, ...}
```

For HuggingFace models with an adapter, pass the `peft.PeftModel` itself as `model`.

### WandB integration

```python
import wandb

wandb.init(project="evals")

def log_progress(info):
    wandb.log({f"{info['eval']}/score": info["score_so_far"],
               f"{info['eval']}/progress": info["done"] / info["total"]})

results = quick_eval(model=llm, callback=log_progress)
for name, r in results.items():
    wandb.log({f"{name}/final_score": r["score"],
               f"{name}/tokens_per_second": r["timing"]["tokens_per_second"]})
```

## Built-in benchmarks

| Name | Dataset | Scorer | Notes |
|---|---|---|---|
| gsm8k | openai/gsm8k | number_extract | `####` delimiter |
| math | EleutherAI/hendrycks_math | boxed_latex | 7 subject configs |
| mmlu | cais/mmlu | letter_match | 57 subjects, knowledge retention |
| mbpp | google-research-datasets/mbpp | code_exec | task_id 11–510 |
| humaneval | openai/openai_humaneval | code_exec | Prepends prompt |
| livecodebench_v5 | PrimeIntellect/LiveCodeBench-v5 | code_exec | stdin/func test types |
| arc | allenai/ai2_arc | letter_match | ARC-Challenge |

## CLI reference

**Inference**

| Flag | Default | Description |
|---|---|---|
| `--model` | (required) | Model name or path. Repeat for multiple. |
| `--backend` | `vllm` | `vllm` (GPU) or `hf` (CPU/Mac/CUDA). |
| `--device` | `cuda` | Inference device. |
| `--batch_size` | `default` | Prompts per generate call: an int, `all` (one call), `auto` (fit GPU memory), or `default` (1024 for vLLM, 8 for HF). |
| `--max_new_tokens` | `512` | Token limit, or `auto` to maximize from GPU memory. |
| `--temperature` | `0.0` | Sampling temperature. 0 = greedy. |
| `--top_p` | `1.0` | Nucleus sampling `top_p`. |
| `--seed` | — | Sampling seed (vLLM `SamplingParams.seed`; `torch.manual_seed` for HF). |
| `--samples_per_prompt` | `1` | Samples per prompt for non-code evals; reports mean@n. Needs `--temperature > 0`. |
| `--lora` | — | Local PEFT LoRA adapter directory applied on top of `--model`. |
| `--max_lora_rank` | `64` | Largest LoRA rank vLLM allocates for; must be ≥ the adapter's `r`. |
| `--tensor_parallel` | `1` | Number of GPUs for tensor parallelism (vLLM only). |
| `--think` | off | Enable thinking mode for reasoning models (see below). |

**Eval specification**

| Flag | Default | Description |
|---|---|---|
| `--eval_config` | — | YAML config path, or `default`. |
| `--dataset` | — | HuggingFace dataset (inline mode). |
| `--config` | — | Dataset config name. Repeat for multiple. |
| `--split` | `test` | Dataset split. |
| `--question_field` | — | Prompt field. |
| `--answer_field` | — | Ground truth field. |
| `--scorer` | `exact_match` | `exact_match`, `number_extract`, `boxed_latex`, `math_verify`, `letter_match`, `code_exec`. |
| `--delimiter` | — | Ground-truth delimiter for `number_extract` / `math_verify` (e.g. `####`). |
| `--formatter` | `plain` | `plain`, `multiple_choice`, `code_completion`. |
| `--few_shot` | — | Number of few-shot examples from train split. |
| `--few_shot_split` | `train` | Split to sample few-shot examples from. |
| `--few_shot_seed` | `42` | Random seed for few-shot sampling. |
| `--pass_k` | — | Samples for pass@k (code evals). Sets temperature to 0.8. |
| `--filter` | — | Row filter expression (e.g. `task_id >= 11`). |
| `--sandbox` | `auto` | Code execution sandbox: `auto`, `docker`, `bwrap`, `none`. |
| `--limit` | — | Evaluate only first N examples. |

**Output**

| Flag | Default | Description |
|---|---|---|
| `--output` | `./results` | Results directory. |
| `--comment` | — | Free-text run comment. |
| `--compare` | — | Compare 2+ result files instead of running evals. |

## YAML configuration

```yaml
- name: gsm8k
  dataset: openai/gsm8k
  config: ['main']
  split: test
  question_field: question
  answer_field: answer
  system_prompt: "Solve step by step. Put your answer after ####."
  scorer: number_extract
  delimiter: "####"
  few_shot: 5                # optional
  few_shot_split: train      # optional
  max_new_tokens: 1024       # optional per-eval override
  samples_per_prompt: 4      # optional per-eval override (non-code evals)
```

`examples/math_boxed.yaml` holds MATH-500 and GSM8K test configs that ask for a `\boxed{}` answer and score it with `math_verify`.

## Scorers

| Scorer | What it does |
|---|---|
| `exact_match` | Whitespace/case-normalized string equality. |
| `number_extract` | Number after `delimiter`, else the last number in the output. |
| `boxed_latex` | Last `\boxed{}` (falls back to the last number), light LaTeX normalization. |
| `math_verify` | Last `\boxed{}` checked for mathematical equivalence with [math-verify](https://github.com/huggingface/Math-Verify) (`\dfrac{1}{2}` = `0.5`, `72.0` = `72`, sets, intervals, `\text{}` answers). **No box scores 0**, with no number fallback. With `delimiter`, the ground truth is the text after it with commas removed (GSM8K `#### 1,000` → `1000`). Needs `.[math]`. |
| `letter_match` | Multiple-choice letter A–D. |
| `code_exec` | Runs the extracted code against the test asserts in a sandbox. |

math-verify's built-in timeouts are disabled: they rely on `signal.alarm`, which fails outside the main thread (the runner scores in a worker thread), and on Windows they start a process per call. So scores don't depend on thread or platform, but a pathological expression can't be interrupted. math-verify logs a one-time warning about this.

## Thinking mode

By default prompts are built with thinking **off**. `enable_thinking=<--think>` is passed to `tokenizer.apply_chat_template`. Qwen3's template then appends an empty `<think>\n\n</think>\n\n` block, which is how Qwen3 turns thinking off. Templates that don't use the kwarg ignore it. For templates that always open a `<think>` block in the generation prompt, a dangling `<think>` opener is still stripped, as before.

## LoRA adapters

`--lora PATH` evaluates a local PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`) on top of `--model`:

- **vLLM**: the engine is started with `enable_lora=True, max_lora_rank=--max_lora_rank`, and every generate call carries a `LoRARequest`. Its int id comes from the adapter's absolute path and weights hash, so an adapter overwritten in place is never served from vLLM's cache. An adapter whose `r` is above `--max_lora_rank` is rejected before the model loads.
- **HF**: the adapter is attached with `peft.PeftModel.from_pretrained` (needs `.[lora]`).

Results are keyed as `<model>::lora=<abs adapter path>`, so summaries and `--compare` show the checkpoint name. One adapter per run.

## Sampling: mean@k

`--samples_per_prompt N` (or `samples_per_prompt:` per eval in YAML) samples N completions per prompt for non-code evals. Each sample is scored, an example's score is the mean over its samples, and the eval score is the mean over examples (metric `mean@N`). Each example record stores `sample_scores` and `samples`, which hold the full text, parsed answer, failure type and truncation flag per sample. `correct` counts examples with at least one correct sample. Use `--seed` for reproducible sampling and `--top_p` for nucleus sampling. Code evals keep using `--pass_k`.

## Throughput with vLLM

vLLM batches and schedules requests itself, so it is fastest when given many prompts at once. Small chunks (the old default of 8) leave the GPU idle between calls. The vLLM backend now sends 1024 prompts per call by default; `--batch_size all` sends a whole eval in one call. Partial results are saved between calls, so larger batches mean less progress is saved if a run is interrupted mid-call. The HF backend keeps its default of 8, since it pads every chunk to one tensor. With `--max_new_tokens auto`, the default batch size stays 8 because the token budget is sized for one chunk; `--batch_size all` can't be combined with it.

## Sandboxed code execution

Code evals (`code_exec` scorer) run model-generated code. Sandbox options:

| Mode | Platform | Isolation |
|---|---|---|
| `bwrap` | Linux | Read-only FS, no network, PID namespace, auto-detected |
| `docker` | Any | `--network=none --memory=512m --pids-limit=64`, explicit opt-in |
| `none` | Any | Subprocess with restricted env vars and resource limits |

`auto` selects bwrap if it is installed **and** can actually create a sandbox (checked once at startup), otherwise falls back to `none` with a warning. On Ubuntu 24.04+, AppArmor blocks the unprivileged user namespaces bwrap needs by default. Use `--sandbox docker` to opt into Docker isolation.

## Resume and fingerprinting

Runs are fingerprinted (model, eval config, generation params including `samples_per_prompt`/`seed`/`top_p`, backend, think mode, and the LoRA adapter's absolute path plus SHA-256 of its weights and config). Partial results are saved after each batch. On restart, matching partial files resume from where they left off, so results from different checkpoints or sampling settings are never mixed. Examples are matched by content hash, not row index. The adapter identity, sampling settings and package version are also recorded in the result file's `manifest`.

## Running tests

```bash
pip install -e ".[test]"
pytest
```

Tests run on Python 3.10+ without GPU, vLLM, or network access. The `math_verify` equivalence tests are skipped unless `math-verify` is installed (`pip install -e ".[test,math]"`).
