"""Metric functions for subregion-separation.

All functions operate on plain dicts of tensors — no model objects.
Input format: {region_label: (L+1, D) tensor, CPU float32}.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dispersion(vectors: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean pairwise cosine distance among a set of region vectors, per layer.

    Low dispersion = model collapses sub-regions toward a shared representation.
    High dispersion = model maintains granular, separable sub-regional representations.

    Args:
        vectors: {region_label: (L+1, D)} — at least 2 entries.

    Returns:
        (L+1,) tensor of mean pairwise cosine distances (= 1 - cosine_similarity).
    """
    vs = list(vectors.values())
    n  = len(vs)
    if n < 2:
        return torch.zeros(vs[0].shape[0] if vs else 1)

    mat = torch.stack(vs)  # (n, L+1, D)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            cos_sim = F.cosine_similarity(mat[i], mat[j], dim=-1)  # (L+1,)
            pairs.append(1.0 - cos_sim)

    return torch.stack(pairs).mean(dim=0)  # (L+1,)


def pairwise_cosine(
    vectors: dict[str, torch.Tensor],
) -> dict[tuple[str, str], torch.Tensor]:
    """All pairwise cosine similarities between region vectors, per layer.

    Returns:
        {(label_a, label_b): (L+1,) cosine similarity tensor}
        One entry per unordered pair (i < j in insertion order).
    """
    labels = list(vectors.keys())
    result: dict[tuple[str, str], torch.Tensor] = {}
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if j <= i:
                continue
            result[(a, b)] = F.cosine_similarity(vectors[a], vectors[b], dim=-1)
    return result


def norms(vectors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Per-region L2 norm at each layer.

    Returns:
        {region_label: (L+1,) norm tensor}
    """
    return {label: v.norm(dim=-1) for label, v in vectors.items()}
