"""Difference-of-means concept vectors, per layer.

v_l = mean over pairs of (h_l(target item) - h_l(source item)), on mean-pooled states. With the same pairs on both
sides this equals mean(target) - mean(source); computing it pair-wise keeps the pairing explicit and lets other
statistics (consistency, per-pair differences) use the same indices.
"""
import numpy as np
import pandas as pd
from .activations import load_run


def pair_indices(items, source, target):
    """Row indices (target, source) of every group that has both labels and whose two texts differ."""
    idx = {(g, l): i for i, (g, l) in enumerate(zip(items.group, items.label))}
    same = items.get("same_text_as", pd.Series([""] * len(items))).astype(str)
    groups = [g for g in items[(items.label == target) & ~same.str.contains(source)].group.unique() if (g, source) in idx]
    return np.array([idx[(g, target)] for g in groups], dtype=int), np.array([idx[(g, source)] for g in groups], dtype=int)


def diff_of_means(acts, iT, iS):
    """acts: items x (L+1) x d (any float dtype). Layer by layer, in float32 (large runs stay float16 in memory)."""
    return np.stack([acts[iT, l].astype(np.float32).mean(0) - acts[iS, l].astype(np.float32).mean(0) for l in range(acts.shape[1])])


def mean_norms(acts, rows=None):
    """Mean L2 norm of the (mean-pooled) states per layer."""
    a = acts if rows is None else acts[rows]
    return np.array([np.linalg.norm(a[:, l].astype(np.float32), axis=-1).mean() for l in range(a.shape[1])])


def concept_vector(model_id, dataset, source, target, with_norms=False):
    """-> (vec (L+1) x d, n_pairs[, mean state norms per layer]) from a saved activation run."""
    acts, items, _ = load_run(model_id, dataset, dtype=None)
    iT, iS = pair_indices(items, source, target)
    vec = diff_of_means(acts, iT, iS)
    return (vec, len(iT), mean_norms(acts)) if with_norms else (vec, len(iT))


def rescale_to(vec, ref):
    """Rescale every layer of vec to the length of the same layer of ref (compare directions at equal intervention size)."""
    return vec * (np.linalg.norm(ref, axis=-1) / np.maximum(np.linalg.norm(vec, axis=-1), 1e-12))[:, None]


def steering_vectors(cfg):
    """The vectors a steering run used, from its config.json (model, dataset, source, target, norm_matched_to)."""
    vec, n = concept_vector(cfg["model"], cfg["dataset"], cfg["source"], cfg["target"])
    assert n == cfg.get("n_pairs", n), "concept pairs differ from the steering run"
    if cfg.get("norm_matched_to"):
        vec = rescale_to(vec, concept_vector(cfg["model"], cfg["norm_matched_to"], cfg["source"], cfg["target"])[0])
    return vec
