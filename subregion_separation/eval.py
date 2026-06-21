"""Evaluation orchestration for subregion-separation.

run_eval() is the main entry point: given a loaded model, a list of region
labels, and a list of questions, it computes persona-difference vectors for
every region and returns an EvalResult that can be saved to disk and reloaded
independently of the model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from .persona_vectors import LoadedModel, PoolingMode, persona_vector


@dataclass
class EvalResult:
    vectors:     dict[str, torch.Tensor]  # {region_label: (L+1, D)}
    model_id:    str
    pooling:     str
    num_layers:  int
    hidden_size: int
    questions:   list[str]
    regions:     list[str]


def run_eval(
    loaded:    LoadedModel,
    regions:   list[str],
    questions: list[str],
    pooling:   PoolingMode = "last",
    verbose:   bool = True,
) -> EvalResult:
    """Compute persona-difference vectors for every region.

    Args:
        loaded:    Model from load_model().
        regions:   List of region label strings (e.g. ["Paris, France", ...]).
        questions: List of question strings.
        pooling:   Token-position pooling strategy.
        verbose:   Print progress to stdout.

    Returns:
        EvalResult with vectors for all regions.
    """
    vectors: dict[str, torch.Tensor] = {}
    for i, region in enumerate(regions):
        if verbose:
            print(f"  [{i+1}/{len(regions)}] {region}")
        vectors[region] = persona_vector(loaded, region, questions, pooling=pooling)

    return EvalResult(
        vectors=vectors,
        model_id=getattr(loaded.model.config, "_name_or_path", "unknown"),
        pooling=pooling,
        num_layers=loaded.num_layers,
        hidden_size=loaded.hidden_size,
        questions=list(questions),
        regions=list(regions),
    )


def save_result(result: EvalResult, path: str) -> None:
    """Save an EvalResult to disk with torch.save."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(result, path)


def load_result(path: str) -> EvalResult:
    """Load an EvalResult saved with save_result()."""
    import sys
    import subregion_separation, subregion_separation.eval
    sys.modules.setdefault("grain_bench", subregion_separation)
    sys.modules.setdefault("grain_bench.eval", subregion_separation.eval)
    return torch.load(path, weights_only=False)
