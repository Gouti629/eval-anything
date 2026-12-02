from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import torch
from tqdm import tqdm

from eval_anything import __version__
from eval_anything.evals.generic import GenericEval, config_fingerprint, validate_config
from eval_anything.models import load_model
from eval_anything.plotting.compare import plot_comparison, sanitize_model_name
from eval_anything.utils.checkpoint import (
    final_path,
    find_matching_partial,
    is_example_done,
    partial_path,
    save_state_atomic,
)
from eval_anything.utils.generation import batched_generate

_save_state_atomic = save_state_atomic
_partial_path = partial_path
_final_path = final_path
_find_matching_partial = find_matching_partial
_is_example_done = is_example_done


_DEFAULT_BATCH_SIZES = {"vllm": 1024, "hf": 8}
_ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _resolve_batch_size(batch_size, backend: str, auto_tokens: bool = False):
    """Map the public batch_size value to int | "all" | None (None = auto-tune).

    ``"default"`` resolves per backend: vLLM schedules requests itself and is
    starved by small chunks, so it gets a large default; HF keeps 8. With
    max_new_tokens auto-tuning, the token budget is sized for one chunk, so
    ``"default"`` keeps the pre-0.2 value of 8 and ``"all"`` is rejected.
    """
    if batch_size == "default":
        return 8 if auto_tokens else _DEFAULT_BATCH_SIZES.get(backend, 8)
    if batch_size == "all" and auto_tokens:
        raise ValueError("batch_size='all' cannot be combined with max_new_tokens auto-tuning; "
                         "pass a numeric batch_size or a fixed max_new_tokens")
    if batch_size is None or batch_size == "all":
        return batch_size
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError(f"batch_size must be an int >= 1, 'all', 'default' or None (auto), got {batch_size!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    return batch_size


def _chunk_size(batch_size, n_items: int) -> int:
    if batch_size == "all":
        return max(n_items, 1)
    return batch_size


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _adapter_identity(lora_path: str) -> dict:
    """Identify a LoRA adapter by absolute path and content hashes.

    Goes into the run fingerprint and manifest, so a resumed run can never mix
    results from two different checkpoints, even ones saved to the same path.
    """
    abs_path = os.path.abspath(lora_path)
    if not os.path.isdir(abs_path):
        raise FileNotFoundError(f"LoRA adapter directory not found: {abs_path}")
    config_file = os.path.join(abs_path, "adapter_config.json")
    if not os.path.isfile(config_file):
        raise FileNotFoundError(f"LoRA adapter at {abs_path} has no adapter_config.json")
    weights = next(
        (os.path.join(abs_path, f) for f in _ADAPTER_WEIGHT_FILES if os.path.isfile(os.path.join(abs_path, f))),
        None,
    )
    if weights is None:
        raise FileNotFoundError(f"LoRA adapter at {abs_path} has none of {list(_ADAPTER_WEIGHT_FILES)}")

    rank = None
    try:
        with open(config_file) as f:
            rank = json.load(f).get("r")
    except (OSError, ValueError):
        pass

    return {
        "path": abs_path,
        "weights_file": os.path.basename(weights),
        "weights_sha256": _sha256_file(weights),
        "config_sha256": _sha256_file(config_file),
        "rank": rank,
    }


def _lora_int_id(identity: dict) -> int:
    """Stable positive int id for vLLM, derived from path and weights hash.

    Including the weights hash means overwriting an adapter in place yields a
    new id, so vLLM's adapter cache cannot serve the stale weights.
    """
    key = f"{identity['path']}|{identity['weights_sha256']}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (2**31 - 1) + 1


def _build_lora_request(identity: dict):
    from vllm.lora.request import LoRARequest

    name = f"{os.path.basename(identity['path']) or 'adapter'}-{identity['weights_sha256'][:8]}"
    return LoRARequest(name, _lora_int_id(identity), identity["path"])


def _check_lora_rank(identity: dict, max_lora_rank: int):
    rank = identity.get("rank")
    if isinstance(rank, int) and rank > max_lora_rank:
        raise ValueError(
            f"LoRA adapter rank r={rank} exceeds max_lora_rank={max_lora_rank}; "
            f"pass --max_lora_rank {rank} (or larger)"
        )


def _check_scorer_dependencies(eval_configs: list[dict]):
    """Fail before model loading if a scorer's optional dependency is missing.

    Scoring errors are recorded per example (status "error", score 0), so a
    missing package would otherwise surface as a silent 0% after generation.
    """
    if any(cfg.get("scorer") == "math_verify" for cfg in eval_configs):
        from eval_anything.rewards.scorers import _load_math_verify
        _load_math_verify()


def _effective_samples_per_prompt(eval_obj: GenericEval, samples_per_prompt: int) -> int:
    if eval_obj.is_code_eval:
        return 1
    return eval_obj.samples_per_prompt or samples_per_prompt


def _validate_sampling(eval_configs: list[dict], samples_per_prompt: int, temperature: float, top_p: float):
    if isinstance(samples_per_prompt, bool) or not isinstance(samples_per_prompt, int) or samples_per_prompt < 1:
        raise ValueError(f"samples_per_prompt must be an integer >= 1, got {samples_per_prompt!r}")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if temperature > 0:
        return
    for cfg in eval_configs:
        if cfg.get("scorer") == "code_exec":
            continue
        k = cfg.get("samples_per_prompt") or samples_per_prompt
        if k > 1:
            raise ValueError(
                f"Eval {cfg.get('name', '?')!r} uses samples_per_prompt={k} with temperature={temperature}; "
                f"greedy decoding would make every sample identical. Set temperature > 0."
            )


def _run_fingerprint(
    models: list[str],
    eval_configs: list[dict],
    gen_params: dict,
    think: bool = False,
    adapter: dict | None = None,
) -> str:
    parts = {
        "models": sorted(models),
        "evals": [config_fingerprint(c, gen_params) for c in eval_configs],
        "gen": gen_params,
        "think": think,
        "adapter": adapter,
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def _build_manifest(models, eval_configs, gen_params, device, think, backend="vllm", lora=None):
    gpu_name = None
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = 0
        if ":" in device:
            try:
                idx = int(device.split(":")[1])
            except ValueError:
                pass
        gpu_name = torch.cuda.get_device_name(idx)

    return {
        "models": models,
        "eval_configs": eval_configs,
        "generation": gen_params,
        "device": device,
        "gpu": gpu_name,
        "think": think,
        "backend": backend,
        "lora": lora,
        "eval_anything_version": __version__,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
    }


def _print_summary(results: dict):
    if not results:
        return

    model_names = list(results.keys())
    all_evals = set()
    for m in model_names:
        all_evals.update(results[m].keys())
    eval_names = sorted(all_evals)

    col_width = max(len(sanitize_model_name(m)) for m in model_names) + 2
    header = f"{'Model':<{col_width}}"
    for e in eval_names:
        header += f" | {e:>8}"
    print()
    print(header)
    print("-" * len(header))
    for model in model_names:
        row = f"{sanitize_model_name(model):<{col_width}}"
        for e in eval_names:
            if e in results[model]:
                score = results[model][e]["score"]
                row += f" | {score:>7.1%}"
            else:
                row += f" | {'N/A':>7}"
        print(row)
    print()


def load_eval_configs(path_or_name: str) -> list[dict]:
    """Load eval configs from a YAML file or the built-in defaults."""
    import importlib.resources

    import yaml

    if path_or_name == "default":
        ref = importlib.resources.files("eval_anything").joinpath("default_evals.yaml")
        text = ref.read_text(encoding="utf-8")
    else:
        with open(path_or_name) as f:
            text = f.read()

    configs = yaml.safe_load(text)
    if not isinstance(configs, list):
        raise ValueError("eval config YAML must be a list of eval definitions")
    return configs


def _detect_backend(model) -> str:
    """Detect whether a model object is vLLM or HuggingFace."""
    if hasattr(model, "llm_engine"):
        return "vllm"
    return "hf"


def _make_generate_fn(backend: str, model, tokenizer, lora_request=None):
    """Return a unified generate(prompts, **kwargs) callable.

    ``lora_request`` applies to the vLLM backend only; HF adapters are attached
    to the model at load time.
    """
    if backend == "hf":
        from eval_anything.utils.generation_hf import batched_generate_hf

        def _gen(prompts, **kw):
            return batched_generate_hf(model, tokenizer, prompts, **kw)

        return _gen

    def _gen(prompts, **kw):
        if lora_request is not None:
            kw["lora_request"] = lora_request
        return batched_generate(model, prompts, **kw)

    return _gen


def evaluate(
    models: list[str],
    eval_configs: list[dict],
    comment: str | None = None,
    output_dir: str = "./results",
    batch_size: int | str | None = "default",
    max_new_tokens: int | None = 512,
    temperature: float = 0.0,
    pass_k: int | None = None,
    device: str = "cuda",
    think: bool = False,
    limit: int | None = None,
    backend: str = "vllm",
    tensor_parallel_size: int = 1,
    samples_per_prompt: int = 1,
    seed: int | None = None,
    top_p: float = 1.0,
    lora_path: str | None = None,
    max_lora_rank: int = 64,
) -> str:
    """Evaluate one or more models on a list of eval configs; return the results path.

    batch_size: prompts per generate call. ``"default"`` = 1024 for vLLM, 8 for
    HF; ``"all"`` = a single call with every prompt; ``None`` = auto-tune.
    samples_per_prompt: for non-code evals, sample n completions per prompt and
    report mean@n (example score = mean over samples). Code evals use pass_k.
    lora_path: local PEFT adapter directory applied on top of the base model.
    """
    for cfg in eval_configs:
        errors = validate_config(cfg)
        if errors:
            raise ValueError(f"Invalid eval config {cfg.get('name', '?')}: {'; '.join(errors)}")

    batch_size = _resolve_batch_size(batch_size, backend, auto_tokens=max_new_tokens is None)
    if max_new_tokens is not None and max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if pass_k is not None and pass_k < 1:
        raise ValueError(f"pass_k must be >= 1, got {pass_k}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    _validate_sampling(eval_configs, samples_per_prompt, temperature, top_p)

    adapter = None
    if lora_path is not None:
        if len(models) > 1:
            raise ValueError("lora_path applies to a single base model; pass exactly one model")
        adapter = _adapter_identity(lora_path)
        if backend == "vllm":
            _check_lora_rank(adapter, max_lora_rank)

    _check_scorer_dependencies(eval_configs)

    os.makedirs(output_dir, exist_ok=True)

    auto_batch = batch_size is None
    auto_tokens = max_new_tokens is None
    if batch_size is None:
        batch_size = 8
    if max_new_tokens is None:
        max_new_tokens = 512

    gen_params = {
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "pass_k": pass_k,
        "limit": limit,
        "backend": backend,
        "auto_batch": auto_batch,
        "auto_tokens": auto_tokens,
        "samples_per_prompt": samples_per_prompt,
        "seed": seed,
        "top_p": top_p,
    }

    lora_manifest = None
    if adapter is not None:
        lora_manifest = {**adapter, "max_lora_rank": max_lora_rank if backend == "vllm" else None}

    fingerprint = _run_fingerprint(models, eval_configs, gen_params, think=think, adapter=adapter)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    existing = _find_matching_partial(output_dir, fingerprint)
    if existing is not None:
        state = existing
        timestamp = state.get("timestamp", timestamp)
        print(f"Resuming run (fingerprint {fingerprint})")
    else:
        state = {
            "timestamp": timestamp,
            "fingerprint": fingerprint,
            "comment": comment,
            "manifest": _build_manifest(models, eval_configs, gen_params, device, think, backend,
                                        lora=lora_manifest),
            "results": {},
            "config": gen_params,
            "examples": {},
            "timing": {},
        }

    partial_file = _partial_path(output_dir, fingerprint)
    final_file = _final_path(output_dir, timestamp)

    eval_objects = []
    for cfg in eval_configs:
        eval_objects.append(GenericEval(cfg, think=think))

    try:
        for model_path in models:
            model_key = model_path
            lora_request = None
            print(f"\nLoading model: {model_path} (backend={backend})")
            if adapter is not None:
                # Key results by base+adapter so summaries and --compare show the checkpoint.
                model_key = f"{model_path}::lora={adapter['path']}"
                print(f"  LoRA adapter: {adapter['path']} (sha256 {adapter['weights_sha256'][:12]})")
            if backend == "hf":
                from eval_anything.models.loader_hf import load_model_hf
                hf_kwargs = {"lora_path": adapter["path"]} if adapter is not None else {}
                llm, tokenizer = load_model_hf(model_path, device=device, **hf_kwargs)
            else:
                lora_kwargs = {}
                if adapter is not None:
                    lora_kwargs = {"enable_lora": True, "max_lora_rank": max_lora_rank}
                    lora_request = _build_lora_request(adapter)
                llm, tokenizer = load_model(model_path, device=device,
                                            tensor_parallel_size=tensor_parallel_size, **lora_kwargs)

            if auto_batch or auto_tokens:
                from eval_anything.utils.auto_tune import auto_tune_params
                batch_size, max_new_tokens = auto_tune_params(
                    llm, backend,
                    batch_size=None if auto_batch else batch_size,
                    max_new_tokens=None if auto_tokens else max_new_tokens,
                )

            generate_fn = _make_generate_fn(backend, llm, tokenizer, lora_request=lora_request)

            model_info = state["manifest"].setdefault("model_info", {})
            try:
                if backend == "vllm":
                    dtype_str = str(llm.llm_engine.model_config.dtype).replace("torch.", "")
                else:
                    dtype_str = str(llm.dtype).replace("torch.", "")
            except Exception:
                dtype_str = "unknown"
            model_info[model_key] = {"dtype": dtype_str}

            if model_key not in state["results"]:
                state["results"][model_key] = {}
            if model_key not in state["examples"]:
                state["examples"][model_key] = {}
            if model_key not in state.get("timing", {}):
                state.setdefault("timing", {})[model_key] = {}

            for eval_obj in eval_objects:
                eval_name = eval_obj.name

                if eval_name in state["results"].get(model_key, {}):
                    result = state["results"][model_key][eval_name]
                    if result.get("_complete", False):
                        print(f"  Skipping {eval_name} (already complete)")
                        continue

                print(f"  Running {eval_name}...")
                data = eval_obj.load_data()
                if limit is not None:
                    data = data[:limit]

                if eval_name not in state["examples"][model_key]:
                    state["examples"][model_key][eval_name] = []

                eval_max_tokens = eval_obj.max_new_tokens or max_new_tokens
                use_pass_k = pass_k is not None and eval_obj.is_code_eval
                mean_k = _effective_samples_per_prompt(eval_obj, samples_per_prompt)
                if eval_obj.is_code_eval and samples_per_prompt > 1:
                    print(f"    note: samples_per_prompt ignored for code eval {eval_name} (use --pass_k)")
                num_samples = pass_k if use_pass_k else mean_k
                sample_temp = temperature if temperature > 0 else (0.8 if use_pass_k else 0.0)

                ctr = {"total_score": 0.0, "correct": 0, "incorrect": 0,
                       "timed_out": 0, "oom_count": 0, "errored": 0,
                       "truncated_count": 0}
                failure_types: dict[str, int] = {}
                n_done = 0
                total_gen_tokens = 0
                total_gen_time = 0.0
                total_score_time = 0.0

                for existing_ex in state["examples"][model_key][eval_name]:
                    n_done += 1
                    st = existing_ex.get("status", "unknown")
                    if st == "ok":
                        ctr["total_score"] += existing_ex["score"]
                        ctr["correct"] += 1
                    elif st == "incorrect":
                        ctr["incorrect"] += 1
                    elif st == "timeout":
                        ctr["timed_out"] += 1
                    elif st == "oom":
                        ctr["oom_count"] += 1
                    elif st == "error":
                        ctr["errored"] += 1
                    else:
                        ctr["errored"] += 1

                done_ids = {
                    ex["example_id"]
                    for ex in state["examples"][model_key][eval_name]
                    if "example_id" in ex
                }
                remaining = [
                    (i, ex) for i, ex in enumerate(data)
                    if ex["example_id"] not in done_ids
                ]

                remaining_with_prompts = [
                    (i, ex, eval_obj.format_prompt(ex, tokenizer))
                    for i, ex in remaining
                ]

                start_time = time.time()
                pbar = tqdm(total=len(data), initial=n_done, desc=f"    {eval_name}")

                executor = ThreadPoolExecutor(max_workers=1)
                pending_future = None
                pending_gen_tokens = 0

                step = _chunk_size(batch_size, len(remaining_with_prompts))
                chunk_idx = 0
                _last_save = time.time()
                while chunk_idx < len(remaining_with_prompts):
                    if pending_future is not None:
                        score_start = time.time()
                        records = pending_future.result()
                        total_score_time += time.time() - score_start
                        _apply_records(records, state, model_key, eval_name, ctr, pbar, failure_types)
                        total_gen_tokens += pending_gen_tokens
                        if time.time() - _last_save >= 30:
                            _save_state_atomic(partial_file, state)
                            _last_save = time.time()
                        pending_future = None

                    chunk = remaining_with_prompts[chunk_idx : chunk_idx + step]
                    batch_indices = [item[0] for item in chunk]
                    batch_examples = [item[1] for item in chunk]
                    prompts = [item[2] for item in chunk]

                    gen_start = time.time()
                    try:
                        outputs = generate_fn(
                            prompts,
                            max_new_tokens=eval_max_tokens,
                            temperature=sample_temp,
                            num_return_sequences=num_samples,
                            top_p=top_p,
                            seed=seed,
                        )
                        total_gen_time += time.time() - gen_start
                    except Exception as e:
                        total_gen_time += time.time() - gen_start
                        print(f"\n    Generation error: {e}")
                        for idx, ex in zip(batch_indices, batch_examples):
                            state["examples"][model_key][eval_name].append({
                                "idx": idx,
                                "example_id": ex["example_id"],
                                "question": str(ex["question"])[:500],
                                "ground_truth": _serialize_gt(ex["ground_truth"]),
                                "model_output": None,
                                "extracted": None,
                                "parse_status": "error",
                                "score": 0.0,
                                "status": "error",
                            })
                            ctr["errored"] += 1
                            pbar.update(1)
                        _save_state_atomic(partial_file, state)
                        chunk_idx += step
                        continue

                    pending_gen_tokens = sum(r.token_count for r in outputs)
                    pending_future = executor.submit(
                        _score_batch, eval_obj, batch_indices, batch_examples,
                        outputs, use_pass_k, pass_k, mean_k,
                    )
                    chunk_idx += step

                if pending_future is not None:
                    score_start = time.time()
                    records = pending_future.result()
                    total_score_time += time.time() - score_start
                    _apply_records(records, state, model_key, eval_name, ctr, pbar, failure_types)
                    total_gen_tokens += pending_gen_tokens
                    _save_state_atomic(partial_file, state)
                executor.shutdown(wait=False)

                pbar.close()

                elapsed = time.time() - start_time
                n_total = len(data)
                correct = ctr["correct"]
                incorrect = ctr["incorrect"]
                timed_out = ctr["timed_out"]
                oom_count = ctr["oom_count"]
                errored = ctr["errored"]
                truncated_count = ctr["truncated_count"]
                total_score = ctr["total_score"]
                scored_count = correct + incorrect
                infra_failures = timed_out + oom_count + errored
                avg_score = total_score / n_total if n_total > 0 else 0.0

                metric = eval_obj.metric_name
                if use_pass_k:
                    metric = f"pass@{pass_k}"
                elif mean_k > 1:
                    metric = f"mean@{mean_k}"

                state["results"][model_key][eval_name] = {
                    "score": round(avg_score, 4),
                    "n": n_total,
                    "correct": correct,
                    "incorrect": incorrect,
                    "timed_out": timed_out,
                    "oom": oom_count,
                    "errored": errored,
                    "scored": scored_count,
                    "infra_failures": infra_failures,
                    "truncated": truncated_count,
                    "max_new_tokens": eval_max_tokens,
                    "metric": metric,
                    "failure_types": dict(failure_types),
                    "_complete": True,
                }
                if mean_k > 1:
                    state["results"][model_key][eval_name]["samples_per_prompt"] = mean_k

                gen_tok_per_sec = total_gen_tokens / total_gen_time if total_gen_time > 0 else 0
                state.setdefault("timing", {}).setdefault(model_key, {})[eval_name] = {
                    "total_seconds": round(elapsed, 1),
                    "generation_seconds": round(total_gen_time, 1),
                    "scoring_seconds": round(total_score_time, 1),
                    "generated_tokens": total_gen_tokens,
                    "tokens_per_second": round(gen_tok_per_sec, 1),
                    "examples_per_second": round(n_total / elapsed, 2) if elapsed > 0 else 0,
                    "batch_size": step,
                }

                infra_msg = ""
                if infra_failures > 0:
                    infra_msg = f" [{infra_failures} infra failures: {timed_out} timeout, {oom_count} oom, {errored} error]"
                print(f"    {eval_name}: {avg_score:.1%} ({correct}/{n_total}){infra_msg} "
                      f"[{elapsed:.1f}s, {gen_tok_per_sec:.0f} tok/s gen]")

                _save_state_atomic(partial_file, state)

            del llm
            del tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    except KeyboardInterrupt:
        print("\nInterrupted. Saving partial results...")
        _save_state_atomic(partial_file, state)
        print(f"Partial results saved to {partial_file}")
        return partial_file

    for model_key in state["results"]:
        for eval_name in state["results"][model_key]:
            state["results"][model_key][eval_name].pop("_complete", None)

    state["completed"] = datetime.now().isoformat(timespec="seconds")
    _save_state_atomic(final_file, state)

    if os.path.exists(partial_file):
        os.remove(partial_file)

    _print_summary(state["results"])

    if len(models) > 1:
        chart_path = os.path.join(output_dir, f"{timestamp}_comparison.png")
        try:
            plot_comparison(state["results"], chart_path)
            print(f"Comparison chart saved to {chart_path}")
        except Exception as e:
            print(f"Warning: chart generation failed: {e}")

    print(f"Results saved to {final_file}")
    return final_file


def _serialize_gt(ground_truth) -> str | list:
    if isinstance(ground_truth, list):
        return ground_truth
    return str(ground_truth)


def _safe_trunc(text, limit: int) -> str | None:
    if text is None:
        return None
    return str(text)[:limit]


def _score_mean_at_k(eval_obj, ex, gen_result) -> tuple[float, list[dict]]:
    """Score every sample of one example; the example score is their mean.

    Sample texts are stored in full: the final answer sits at the end of the
    output, so truncating would drop exactly the part that was scored.
    """
    per_sample_trunc = gen_result.sample_truncated or [None] * len(gen_result.text)
    sample_results = []
    for sample, trunc in zip(gen_result.text, per_sample_trunc):
        s, info = eval_obj.score(sample, ex["ground_truth"], example=ex)
        sample_results.append({
            "output": sample,
            "score": s,
            "parse_status": info.get("status", "unknown"),
            "parsed": info.get("parsed"),
            "failure_type": info.get("failure_type"),
            "truncated": trunc,
        })
    if not sample_results:
        return 0.0, sample_results
    return sum(sr["score"] for sr in sample_results) / len(sample_results), sample_results


def _score_batch(eval_obj, batch_indices, batch_examples, outputs, use_pass_k, pass_k_val, mean_k=1):
    records = []
    for j, (idx, ex) in enumerate(zip(batch_indices, batch_examples)):
        gen_result = outputs[j]
        sample_outputs = gen_result.text
        was_truncated = gen_result.truncated
        sample_results = None
        error_tb = None

        failure_type = None
        try:
            if mean_k > 1 and not use_pass_k:
                example_score, sample_results = _score_mean_at_k(eval_obj, ex, gen_result)
                first = sample_results[0] if sample_results else {}
                extracted = first.get("parsed") or (
                    eval_obj.extract_answer(sample_outputs[0]) if sample_outputs else None
                )
                parse_status = first.get("parse_status", "unknown")
                failure_type = first.get("failure_type")
                status = "ok" if example_score > 0 else "incorrect"
            elif use_pass_k:
                sample_results = []
                for sample in sample_outputs:
                    s, info = eval_obj.score(sample, ex["ground_truth"], example=ex)
                    sample_results.append({
                        "output": sample[:1000],
                        "score": s,
                        "parse_status": info.get("status", "unknown"),
                        "parsed": info.get("parsed"),
                        "failure_type": info.get("failure_type"),
                    })
                c = sum(1 for sr in sample_results if sr["score"] >= 1.0)
                example_score = pass_at_k(len(sample_results), c, pass_k_val)
                extracted = eval_obj.extract_answer(sample_outputs[0])
                parse_status = sample_results[0]["parse_status"]
                failure_type = sample_results[0].get("failure_type")
                status = "ok" if example_score > 0 else "incorrect"
            else:
                output_text = sample_outputs[0]
                example_score, info = eval_obj.score(
                    output_text, ex["ground_truth"], example=ex
                )
                extracted = info.get("parsed") or eval_obj.extract_answer(output_text)
                parse_status = info.get("status", "unknown")
                failure_type = info.get("failure_type")
                status = "ok" if example_score > 0 else "incorrect"
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            example_score, extracted, parse_status = 0.0, None, "oom"
            status = "oom"
            sample_results = None
            sample_outputs = [None]
        except Exception as exc:
            example_score, extracted = 0.0, None
            parse_status = "error"
            status = "error"
            sample_results = None
            sample_outputs = [None]
            error_tb = "".join(traceback.format_exception_only(type(exc), exc))[:500]

        record = {
            "idx": idx,
            "example_id": ex["example_id"],
            "question": str(ex["question"])[:500],
            "ground_truth": _serialize_gt(ex["ground_truth"]),
            "model_output": _safe_trunc(sample_outputs[0], 1000),
            "extracted": str(extracted)[:500] if extracted else None,
            "parse_status": parse_status,
            "score": example_score,
            "status": status,
            "failure_type": failure_type,
            "truncated": was_truncated,
        }
        if sample_results is not None:
            record["samples"] = sample_results
            if mean_k > 1 and not use_pass_k:
                record["sample_scores"] = [sr["score"] for sr in sample_results]
        if error_tb is not None:
            record["error"] = error_tb
        records.append(record)
    return records


def _apply_records(records, state, model_key, eval_name, ctr, pbar, failure_types=None):
    for record in records:
        state["examples"][model_key][eval_name].append(record)
        s = record["status"]
        if s == "ok":
            ctr["total_score"] += record["score"]
            ctr["correct"] += 1
        elif s == "incorrect":
            ctr["incorrect"] += 1
        elif s == "timeout":
            ctr["timed_out"] += 1
        elif s == "oom":
            ctr["oom_count"] += 1
        else:
            ctr["errored"] += 1
        if record.get("truncated"):
            ctr["truncated_count"] += 1
        ft = record.get("failure_type")
        if ft and failure_types is not None:
            failure_types[ft] = failure_types.get(ft, 0) + 1
        pbar.update(1)


def quick_eval(
    model,
    tokenizer=None,
    eval_configs: str | list[dict] = "default",
    limit: int | None = 50,
    batch_size: int | str | None = "default",
    max_new_tokens: int | None = 512,
    temperature: float = 0.0,
    pass_k: int | None = None,
    think: bool = False,
    output_dir: str | None = None,
    callback: Callable[[dict], None] | None = None,
    samples_per_prompt: int = 1,
    seed: int | None = None,
    top_p: float = 1.0,
    lora_path: str | None = None,
) -> dict:
    """Run evaluations on a pre-loaded model and return results.

    Designed for training-loop integration — accepts a model object directly
    (vLLM LLM or HuggingFace model) instead of a path.

    ``lora_path`` (vLLM only) applies a local PEFT adapter per request; the LLM
    must have been created with ``enable_lora=True``. For HF, pass a PeftModel.

    Returns ``{eval_name: {"score": float, "n": int, ...}, ...}``.
    """
    backend = _detect_backend(model)

    if tokenizer is None:
        if backend == "vllm":
            tokenizer = model.get_tokenizer()
        else:
            raise ValueError("tokenizer is required for HuggingFace models")

    if isinstance(eval_configs, str):
        eval_configs = load_eval_configs(eval_configs)

    for cfg in eval_configs:
        errors = validate_config(cfg)
        if errors:
            raise ValueError(f"Invalid eval config {cfg.get('name', '?')}: {'; '.join(errors)}")

    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    batch_size = _resolve_batch_size(batch_size, backend, auto_tokens=max_new_tokens is None)
    _validate_sampling(eval_configs, samples_per_prompt, temperature, top_p)

    lora_request = None
    if lora_path is not None:
        if backend != "vllm":
            raise ValueError(
                "quick_eval lora_path is only supported for vLLM models; "
                "for HuggingFace, pass a peft PeftModel as `model` instead"
            )
        lora_request = _build_lora_request(_adapter_identity(lora_path))

    _check_scorer_dependencies(eval_configs)

    if batch_size is None or max_new_tokens is None:
        from eval_anything.utils.auto_tune import auto_tune_params
        batch_size, max_new_tokens = auto_tune_params(
            model, backend, batch_size=batch_size, max_new_tokens=max_new_tokens,
        )

    generate_fn = _make_generate_fn(backend, model, tokenizer, lora_request=lora_request)

    results: dict = {}
    all_examples: dict = {}

    for cfg in eval_configs:
        eval_obj = GenericEval(cfg, think=think)
        eval_name = eval_obj.name

        data = eval_obj.load_data()
        if limit is not None:
            data = data[:limit]

        eval_max_tokens = eval_obj.max_new_tokens or max_new_tokens
        use_pass_k = pass_k is not None and eval_obj.is_code_eval
        mean_k = _effective_samples_per_prompt(eval_obj, samples_per_prompt)
        num_samples = pass_k if use_pass_k else mean_k
        sample_temp = temperature if temperature > 0 else (0.8 if use_pass_k else 0.0)

        prompts = [eval_obj.format_prompt(ex, tokenizer) for ex in data]
        step = _chunk_size(batch_size, len(prompts))

        total_score = 0.0
        correct = 0
        incorrect = 0
        errored = 0
        total_gen_tokens = 0
        total_gen_time = 0.0
        total_score_time = 0.0
        examples_list: list[dict] = []
        qe_failure_types: dict[str, int] = {}

        for i in range(0, len(prompts), step):
            chunk_prompts = prompts[i:i + step]
            chunk_data = data[i:i + step]

            gen_start = time.time()
            try:
                outputs = generate_fn(
                    chunk_prompts,
                    max_new_tokens=eval_max_tokens,
                    temperature=sample_temp,
                    num_return_sequences=num_samples,
                    top_p=top_p,
                    seed=seed,
                )
                total_gen_time += time.time() - gen_start
            except Exception as e:
                total_gen_time += time.time() - gen_start
                print(f"  Generation error in {eval_name}: {e}")
                from eval_anything.utils.generation import GenerationResult
                outputs = [GenerationResult(text=[""], token_count=0, truncated=False)
                           for _ in chunk_prompts]

            total_gen_tokens += sum(r.token_count for r in outputs)

            score_start = time.time()
            for ex, gen_result in zip(chunk_data, outputs):
                example_score = 0.0
                status = "error"
                ft = None
                qe_samples = None
                try:
                    if mean_k > 1 and not use_pass_k:
                        example_score, qe_samples = _score_mean_at_k(eval_obj, ex, gen_result)
                        ft = qe_samples[0]["failure_type"] if qe_samples else None
                    elif use_pass_k:
                        sample_results = []
                        for sample in gen_result.text:
                            s, _info = eval_obj.score(sample, ex["ground_truth"], example=ex)
                            sample_results.append(s)
                        c = sum(1 for s in sample_results if s >= 1.0)
                        example_score = pass_at_k(len(sample_results), c, pass_k)
                    else:
                        example_score, _info = eval_obj.score(
                            gen_result.text[0], ex["ground_truth"], example=ex,
                        )
                        ft = _info.get("failure_type")
                    if example_score > 0:
                        correct += 1
                        status = "ok"
                    else:
                        incorrect += 1
                        status = "incorrect"
                    total_score += example_score
                except Exception:
                    errored += 1

                if ft:
                    qe_failure_types[ft] = qe_failure_types.get(ft, 0) + 1
                entry = {
                    "example_id": ex["example_id"],
                    "score": example_score,
                    "status": status,
                    "failure_type": ft,
                }
                if qe_samples is not None:
                    entry["sample_scores"] = [s["score"] for s in qe_samples]
                    entry["samples"] = qe_samples
                examples_list.append(entry)
            total_score_time += time.time() - score_start

            if callback is not None:
                done = min(i + step, len(data))
                scored = correct + incorrect + errored
                callback({
                    "eval": eval_name,
                    "done": done,
                    "total": len(data),
                    "score_so_far": total_score / scored if scored > 0 else 0.0,
                })

        n_total = len(data)
        avg_score = total_score / n_total if n_total > 0 else 0.0

        metric = eval_obj.metric_name
        if use_pass_k:
            metric = f"pass@{pass_k}"
        elif mean_k > 1:
            metric = f"mean@{mean_k}"

        gen_tok_per_sec = total_gen_tokens / total_gen_time if total_gen_time > 0 else 0

        results[eval_name] = {
            "score": round(avg_score, 4),
            "n": n_total,
            "correct": correct,
            "incorrect": incorrect,
            "errored": errored,
            "metric": metric,
            "failure_types": dict(qe_failure_types),
            "timing": {
                "generation_seconds": round(total_gen_time, 1),
                "scoring_seconds": round(total_score_time, 1),
                "generated_tokens": total_gen_tokens,
                "tokens_per_second": round(gen_tok_per_sec, 1),
            },
        }
        if mean_k > 1:
            results[eval_name]["samples_per_prompt"] = mean_k
        all_examples[eval_name] = examples_list
        print(f"  {eval_name}: {avg_score:.1%} ({correct}/{n_total}) [{gen_tok_per_sec:.0f} tok/s]")

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_path = os.path.join(output_dir, f"quick_eval_{timestamp}.json")
        _save_state_atomic(out_path, {
            "results": results,
            "examples": all_examples,
            "timestamp": timestamp,
        })
        print(f"Results saved to {out_path}")

    return results
