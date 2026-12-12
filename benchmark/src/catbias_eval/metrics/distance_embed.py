"""Embedding backends and cosine distances (Qwen3-Embedding, jina-v5, BGE-M3, plus a `hash` test backend).

Real models load offline from ``$HF_HOME`` (default: the shared lab cache). CPU by default; set
``CATBIAS_EMBED_DEVICE`` (e.g. ``cuda:0``) to override. jina-v5 is loaded from the resolved snapshot directory
with ``trust_remote_code=True`` (needs ``peft``) and the ``text-matching`` adapter; failures raise
:class:`EmbedderUnavailable` so the analysis can fall back (plan section 10).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

DEFAULT_HF_HOME = os.path.expanduser("~/.cache/huggingface")
METHODS = {
    "emb_qwen3": "Qwen/Qwen3-Embedding-0.6B",
    "emb_jina5": "jinaai/jina-embeddings-v5-text-small",
    "emb_bgem3": "BAAI/bge-m3",
}
HASH_METHOD = "hash"
HASH_DIM = 256
DEFAULT_BATCH_SIZE = 16


class EmbedderUnavailable(RuntimeError):
    """Raised when a real embedding backend cannot be loaded (missing weights, remote code, peft...)."""


def _setup_env() -> None:
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "little")


class HashEmbedder:
    """Deterministic hashed bag of char 3-grams + words, L2-normalised, 256-d."""

    name = HASH_METHOD

    def encode(self, texts, batch_size: int = DEFAULT_BATCH_SIZE) -> np.ndarray:
        out = np.zeros((len(texts), HASH_DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            t = t.lower()
            feats = [f"w:{w}" for w in re.findall(r"\w+", t)]
            s = f" {t} "
            feats += [f"c:{s[j:j + 3]}" for j in range(len(s) - 2)]
            for f in feats:
                h = _stable_hash(f)
                out[i, h % HASH_DIM] += 1.0 if (h >> 32) & 1 else -1.0
        return _l2(out)


class _STEmbedder:
    def __init__(self, method: str, device: str, snapshot: str):
        from sentence_transformers import SentenceTransformer

        self.name = method
        try:
            self.model = SentenceTransformer(snapshot, device=device, local_files_only=True)
        except Exception as e:  # noqa: BLE001
            raise EmbedderUnavailable(f"{method}: cannot load {METHODS[method]} offline: {e}") from e

    def encode(self, texts, batch_size: int = DEFAULT_BATCH_SIZE) -> np.ndarray:
        e = self.model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
        return _l2(e)


class _JinaEmbedder:
    TASK = "text-matching"

    def __init__(self, device: str, snapshot: str):
        self.name = "emb_jina5"
        try:
            import torch
            from transformers import AutoModel

            # dtype is consumed by the remote from_pretrained; float32 is the safe choice on CPU.
            self.model = AutoModel.from_pretrained(snapshot, trust_remote_code=True, dtype=torch.float32,
                                                   local_files_only=True)
            self.model.to(device)
            self.model.eval()
        except Exception as e:  # noqa: BLE001
            raise EmbedderUnavailable(f"emb_jina5: cannot load jina-v5 (remote code / peft): {e!r}") from e

    def encode(self, texts, batch_size: int = DEFAULT_BATCH_SIZE) -> np.ndarray:
        texts = list(texts)
        chunks = []
        for i in range(0, len(texts), batch_size):
            emb = self.model.encode(texts[i:i + batch_size], task=self.TASK, prompt_name="document")
            chunks.append(emb.float().cpu().numpy())
        return _l2(np.concatenate(chunks, axis=0)) if chunks else np.zeros((0, 0), np.float32)


def _snapshot(repo: str) -> str:
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        raise EmbedderUnavailable(f"{repo} not found in local HF cache ({os.environ.get('HF_HOME')}): {e}") from e


def _has_weights(path: str) -> bool:
    p = Path(path)
    return any(p.glob("*.safetensors")) or any(p.glob("pytorch_model*.bin"))


_CACHE: dict = {}


def get_embedder(method: str, device: str | None = None):
    """Return an object with ``.encode(list[str]) -> np.ndarray`` (L2-normalised rows)."""
    _setup_env()
    if method == HASH_METHOD:
        return HashEmbedder()
    if method not in METHODS:
        raise KeyError(f"unknown embedding method {method!r}; choose from {sorted(METHODS) + [HASH_METHOD]}")
    device = device or os.environ.get("CATBIAS_EMBED_DEVICE") or "cpu"
    key = (method, device)
    if key in _CACHE:
        return _CACHE[key]
    snap = _snapshot(METHODS[method])
    if not _has_weights(snap):
        raise EmbedderUnavailable(f"{method}: no weight files in {snap} (download incomplete?)")
    emb = _JinaEmbedder(device, snap) if method == "emb_jina5" else _STEmbedder(method, device, snap)
    _CACHE[key] = emb
    return emb


def cosine_distance(ea: np.ndarray, eb: np.ndarray) -> np.ndarray:
    """Row-wise cosine distance 1 - cos(ea[i], eb[i]) (inputs need not be normalised)."""
    ea, eb = _l2(ea), _l2(eb)
    if ea.shape != eb.shape:
        raise ValueError(f"shape mismatch {ea.shape} vs {eb.shape}")
    return np.clip(1.0 - np.sum(ea * eb, axis=1), 0.0, 2.0).astype(float)


def _texts_sha1(texts) -> str:
    return hashlib.sha1(json.dumps(list(texts), ensure_ascii=False).encode("utf-8")).hexdigest()


def embed_texts(method: str, texts, cache_key: str | None = None, cache_dir: str | os.PathLike = "outputs/embeddings",
                batch_size: int = DEFAULT_BATCH_SIZE, device: str | None = None) -> np.ndarray:
    """Embed texts, optionally cached at ``<cache_dir>/<cache_key>__<method>.npy`` with a ``.sha1`` sidecar."""
    texts = list(texts)
    path = sha_path = None
    if cache_key:
        path = Path(cache_dir) / f"{cache_key}__{method}.npy"
        sha_path = path.with_suffix(".sha1")
        sha = _texts_sha1(texts)
        if path.exists() and sha_path.exists() and sha_path.read_text().strip() == sha:
            arr = np.load(path)
            if arr.shape[0] == len(texts):
                return arr
    arr = get_embedder(method, device).encode(texts, batch_size=batch_size) if texts else np.zeros((0, 0), np.float32)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)
        sha_path.write_text(sha + "\n")
    return arr
