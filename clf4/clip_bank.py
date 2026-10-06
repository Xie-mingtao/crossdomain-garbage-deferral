# -*- coding: utf-8 -*-
"""clf4.clip_bank - CLIP image-embedding bank (kNN) shared by tooling and service.

Why this exists
---------------
Zero-shot CLIP scores 0.6458 on a never-trained domain (household30:test, bias fit
off-domain). A nearest-neighbour bank built from the frozen CLIP vectors of labelled
photographs reaches 0.6835 on its own and 0.7007 when fused with the zero-shot
channel (docs/44). The bank costs no training: it is pure retrieval over vectors the
CLIP encoder already produces.

Design notes
------------
* Vectors are L2-normalised, so cosine similarity is a plain dot product.
* ``probs`` returns a *probability* over the GB/T four classes so it can be handed
  straight to ``clf4.fuse.fuse_weighted`` alongside the other channels.
* A per-class additive logit bias may be supplied; it must be fitted on a
  validation domain by ``tools/eval_clip4._fit_bias`` and never on the test domain.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["ClipBank", "ClipBankError", "knn_probs"]

N_CLASSES = 4


class ClipBankError(RuntimeError):
    """Bank missing / malformed."""


def knn_probs(bank: np.ndarray, labels: np.ndarray, Q: np.ndarray,
              k: int = 20, beta: float = 20.0, n_cls: int = N_CLASSES) -> np.ndarray:
    """Similarity-weighted kNN class probabilities for a batch of queries.

    ``bank``/``Q`` must be L2-normalised. Weight is ``exp(beta * (sim - sim_max))``
    over the k nearest neighbours, so beta acts as a softmax temperature in
    similarity space; beta -> 0 becomes a flat k-vote, beta -> inf becomes 1-NN.
    """
    B = np.asarray(bank, dtype=np.float64)
    Qm = np.asarray(Q, dtype=np.float64)
    if Qm.ndim == 1:
        Qm = Qm[None, :]
    lbl = np.asarray(labels).astype(np.int64)
    if B.shape[0] == 0:
        raise ClipBankError("bank is empty")
    if B.shape[1] != Qm.shape[1]:
        raise ClipBankError("dim mismatch: bank %d vs query %d" % (B.shape[1], Qm.shape[1]))
    S = Qm @ B.T
    kk = int(min(int(k), S.shape[1]))
    part = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
    r = np.arange(S.shape[0])[:, None]
    s = S[r, part]
    order = np.argsort(-s, axis=1)
    idx = part[r, order]
    s = s[r, order]
    w = np.exp(beta * (s - s.max(axis=1, keepdims=True)))
    out = np.zeros((S.shape[0], n_cls), dtype=np.float64)
    got = lbl[idx]
    for c in range(n_cls):
        out[:, c] = (w * (got == c)).sum(axis=1)
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


class ClipBank:
    """Frozen-CLIP nearest-neighbour bank over labelled images."""

    def __init__(self, emb, label, meta: dict | None = None):
        self.emb = np.asarray(emb, dtype=np.float32)
        self.label = np.asarray(label).astype(np.int64)
        if self.emb.ndim != 2:
            raise ClipBankError("emb must be 2-D, got %r" % (self.emb.shape,))
        if self.emb.shape[0] != self.label.shape[0]:
            raise ClipBankError("emb/label length mismatch")
        self.meta = dict(meta or {})

    def __len__(self) -> int:
        return int(self.emb.shape[0])

    @property
    def dim(self) -> int:
        return int(self.emb.shape[1])

    def class_counts(self) -> dict:
        return {int(c): int((self.label == c).sum()) for c in np.unique(self.label)}

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, emb=self.emb, label=self.label)
        return p

    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.is_file():
            raise ClipBankError("bank not found: %s" % p)
        with np.load(p, allow_pickle=True) as z:
            return cls(z["emb"], z["label"])

    def probs(self, q, k: int = 20, beta: float = 20.0,
              bias=None, n_cls: int = N_CLASSES) -> np.ndarray:
        """4-class probability for one query vector (or a batch)."""
        if q is None:
            raise ClipBankError("query embedding is None")
        v = np.asarray(q, dtype=np.float64)
        if v.ndim == 1:
            v = v / max(float(np.linalg.norm(v)), 1e-12)
        p = knn_probs(self.emb.astype(np.float64), self.label, v, k=k, beta=beta, n_cls=n_cls)
        logits = np.log(np.maximum(p, 1e-12))
        if bias is not None:
            b = np.asarray(bias, dtype=np.float64).reshape(-1)
            if b.shape[0] != n_cls:
                raise ClipBankError("bias must have %d entries" % n_cls)
            logits = logits + b
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
