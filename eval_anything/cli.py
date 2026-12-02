import argparse

from eval_anything.rewards.scorers import SCORERS
from eval_anything.runner import evaluate


def _parse_batch_size(value: str):
    """'auto' -> None (auto-tune); 'all' / 'default' pass through; else int."""
    if value == "auto":
        return None
    if value in ("all", "default"):
        return value
    return int(value)


def main():
    parser = argparse.ArgumentParser(
        prog="eval-anything",
        description="Lightweight LLM evaluation harness",
    )
    parser.add_argument(
        "--model",
        action="append",
        required=False,
        help="Model name or local checkpoint path (repeat for multiple)",
    )
    parser.add_argument(
        "--compare", nargs="+", metavar="FILE",
        help="Compare result files instead of running evals",
    )

    eval_group = parser.add_argument_group("eval specification (use --eval_config OR inline flags)")
    eval_group.add_argument("--eval_config", type=str, default=None,
                            help="Path to YAML eval config, or 'default' for built-in benchmarks")
    eval_group.add_argument("--dataset", type=str, default=None, help="HuggingFace dataset name")
    eval_group.add_argument("--config", type=str, action="append", default=None,
                            help="HuggingFace dataset config name (repeat for multiple)")
    eval_group.add_argument("--split", type=str, default="test", help="Dataset split")
    eval_group.add_argument("--question_field", type=str, default=None, help="Field name for question/prompt")
    eval_group.add_argument("--answer_field", type=str, default=None, help="Field name for ground truth")
    eval_group.add_argument("--scorer", type=str, default="exact_match",
                            choices=list(SCORERS),
                            help="Scoring method")
    eval_group.add_argument("--delimiter", type=str, default=None,
                            help="Ground-truth delimiter for number_extract / math_verify (e.g. '####')")
    eval_group.add_argument("--formatter", type=str, default="plain",
                            choices=["plain", "multiple_choice", "code_completion"],
                            help="Prompt formatter")
    eval_group.add_argument("--choices_field", type=str, default=None, help="Field name for multiple choice options")
    eval_group.add_argument("--filter", type=str, default=None, help="Filter expression for dataset rows")
    eval_group.add_argument("--system_prompt", type=str, default="", help="System prompt string")
    eval_group.add_argument("--prepend_prompt", action="store_true", help="Prepend question to output before scoring")
    eval_group.add_argument("--eval_name", type=str, default=None, help="Name for inline eval (defaults to dataset name)")
    eval_group.add_argument("--few_shot", type=int, default=None,
                            help="Number of few-shot examples to prepend from train split")
    eval_group.add_argument("--few_shot_split", type=str, default="train",
                            help="Dataset split for few-shot examples (default: train)")
    eval_group.add_argument("--few_shot_seed", type=int, default=42,
                            help="Random seed for few-shot sampling (default: 42)")

    parser.add_argument("--comment", type=str, default=None, help="Free-text comment for logging")
    parser.add_argument("--output", type=str, default="./results", help="Results directory")
    parser.add_argument("--batch_size", type=str, default="default",
                        help="Prompts per generate call: an int, 'all' (one call with every prompt), "
                             "'auto' (fit GPU memory), or 'default' (1024 for vllm, 8 for hf)")
    parser.add_argument("--max_new_tokens", type=str, default="512",
                        help="Generation token limit, or 'auto' to fill GPU memory (default: 512)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature (0.0 = greedy)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Nucleus sampling top_p (default: 1.0)")
    parser.add_argument("--seed", type=int, default=None, help="Sampling seed (default: unseeded)")
    parser.add_argument("--samples_per_prompt", type=int, default=1,
                        help="Samples per prompt for non-code evals; reports mean@n (requires temperature > 0)")
    parser.add_argument("--pass_k", type=int, default=None, help="Number of samples for pass@k (code evals only)")
    parser.add_argument("--lora", type=str, default=None, metavar="PATH",
                        help="Local PEFT LoRA adapter directory to apply on top of --model")
    parser.add_argument("--max_lora_rank", type=int, default=64,
                        help="Maximum LoRA rank vLLM allocates for (must be >= the adapter's r; default: 64)")
    parser.add_argument("--device", type=str, default="cuda", help="Device for inference")
    parser.add_argument("--backend", type=str, default="vllm", choices=["vllm", "hf"],
                        help="Inference backend: vllm (default, GPU required) or hf (HuggingFace, supports CPU)")
    parser.add_argument("--sandbox", type=str, default="auto", choices=["auto", "docker", "bwrap", "none"],
                        help="Code execution sandbox: auto (default), docker, bwrap, or none")
    parser.add_argument("--think", action="store_true", help="Enable thinking mode (keep <think> token in prompt)")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N examples per eval")
    parser.add_argument("--tensor_parallel", type=int, default=1,
                        help="Number of GPUs for tensor parallelism (vLLM only, default: 1)")

    args = parser.parse_args()

    if args.compare:
        from eval_anything.comparison import print_comparison
        print_comparison(args.compare)
        return

    if not args.model:
        parser.error("--model is required when running evaluations")

    if args.sandbox != "auto":
        from eval_anything.rewards.code_execution import set_sandbox_mode
        set_sandbox_mode(args.sandbox)

    temperature = args.temperature
    if args.pass_k is not None and temperature == 0.0:
        temperature = 0.8

    try:
        batch_size = _parse_batch_size(args.batch_size)
    except ValueError:
        parser.error(f"--batch_size must be an integer, 'all', 'auto' or 'default', got {args.batch_size!r}")
    max_new_tokens = None if args.max_new_tokens == "auto" else int(args.max_new_tokens)

    if args.samples_per_prompt < 1:
        parser.error("--samples_per_prompt must be >= 1")
    if args.samples_per_prompt > 1 and temperature <= 0:
        parser.error("--samples_per_prompt > 1 requires --temperature > 0 (greedy samples would be identical)")

    eval_configs = _resolve_eval_configs(args)
    if not eval_configs:
        parser.error("specify --eval_config or --dataset with --question_field and --answer_field")

    evaluate(
        models=args.model,
        eval_configs=eval_configs,
        comment=args.comment,
        output_dir=args.output,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        pass_k=args.pass_k,
        device=args.device,
        think=args.think,
        limit=args.limit,
        backend=args.backend,
        tensor_parallel_size=args.tensor_parallel,
        samples_per_prompt=args.samples_per_prompt,
        seed=args.seed,
        top_p=args.top_p,
        lora_path=args.lora,
        max_lora_rank=args.max_lora_rank,
    )


def _resolve_eval_configs(args) -> list[dict]:
    if args.eval_config:
        return _load_eval_config(args.eval_config)

    if args.dataset and args.question_field and args.answer_field:
        name = args.eval_name or args.dataset.split("/")[-1]
        config = {
            "name": name,
            "dataset": args.dataset,
            "split": args.split,
            "question_field": args.question_field,
            "answer_field": args.answer_field,
            "scorer": args.scorer,
            "formatter": args.formatter,
            "system_prompt": args.system_prompt,
        }
        if args.config:
            config["config"] = args.config if len(args.config) > 1 else args.config[0]
        if args.delimiter:
            config["delimiter"] = args.delimiter
        if args.choices_field:
            config["choices_field"] = args.choices_field
        if args.filter:
            config["filter"] = args.filter
        if args.prepend_prompt:
            config["prepend_prompt"] = True
        if args.few_shot is not None:
            config["few_shot"] = args.few_shot
            config["few_shot_split"] = args.few_shot_split
            config["few_shot_seed"] = args.few_shot_seed
        return [config]

    return []


def _load_eval_config(path: str) -> list[dict]:
    from eval_anything.runner import load_eval_configs
    return load_eval_configs(path)


if __name__ == "__main__":
    main()
