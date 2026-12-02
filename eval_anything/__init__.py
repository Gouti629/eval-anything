__version__ = "0.2.0"  # defined before the runner import: runner reads it

from eval_anything.runner import evaluate, load_eval_configs, quick_eval  # noqa: E402

__all__ = ["evaluate", "quick_eval", "load_eval_configs", "__version__"]
