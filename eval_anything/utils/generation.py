from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GenerationResult:
    text: list[str]
    token_count: int
    truncated: bool
    sample_truncated: list[bool] | None = None


def batched_generate(
    llm,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    num_return_sequences: int = 1,
    top_p: float = 1.0,
    seed: int | None = None,
    lora_request=None,
) -> list[GenerationResult]:
    from vllm import SamplingParams

    sp_kwargs = {
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "n": num_return_sequences,
        "top_p": top_p,
    }
    if seed is not None:
        sp_kwargs["seed"] = seed
    sampling_params = SamplingParams(**sp_kwargs)

    gen_kwargs = {}
    if lora_request is not None:
        gen_kwargs["lora_request"] = lora_request
    outputs = llm.generate(prompts, sampling_params, **gen_kwargs)

    results: list[GenerationResult] = []
    for output in outputs:
        texts = [o.text for o in output.outputs]
        token_count = sum(len(o.token_ids) for o in output.outputs)
        per_sample = [o.finish_reason == "length" for o in output.outputs]
        results.append(GenerationResult(
            text=texts,
            token_count=token_count,
            truncated=any(per_sample),
            sample_truncated=per_sample,
        ))
    return results
