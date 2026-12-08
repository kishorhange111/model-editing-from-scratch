"""The linear algebra of ROME and MEMIT, and CounterFact scoring. No model code here.

GPT-2's MLP output projection is a Conv1D: ``out = k @ W + b`` with keys k ∈ R^{d_k}
(post-GELU activations, d_k = 4·d) and W ∈ R^{d_k × d_v}. Both methods treat W as a linear
associative memory: keys select subjects, values carry facts.

**ROME** (Meng et al. 2022) makes the smallest change to W, measured in the metric of the
key covariance C = E[k kᵀ] over ordinary text, that maps one key k* to a new value v*:

    minimise ‖ΔW‖_C   subject to   k*ᵀ (W + ΔW) + b = v*
    ⇒  ΔW = (C⁻¹ k*) rᵀ / (k*ᵀ C⁻¹ k*),   r = v* − (k*ᵀ W + b).

Any key k with kᵀ C⁻¹ k* = 0 is mapped exactly as before.

**MEMIT** (Meng et al. 2023) writes many memories at once, trading them off against keeping
the existing ones (whose keys have second moment C):

    minimise  λ · tr(ΔWᵀ C ΔW) + ‖K ΔW − R‖²_F
    ⇒  ΔW = (λ C + Kᵀ K)⁻¹ Kᵀ R,

with K (n × d_k) the new keys and R (n × d_v) the residuals each key's value must gain.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch


def rome_delta(W, b, k, v, C_inv_k):
    """Rank-one ΔW so that k @ (W + ΔW) + b == v. ``C_inv_k`` = C⁻¹ k."""
    r = v - (k @ W + (b if b is not None else 0))
    return torch.outer(C_inv_k, r) / (C_inv_k @ k)


def memit_delta(K, R, C, lam):
    """ΔW = (λC + KᵀK)⁻¹ Kᵀ R, solved in float64."""
    K64, R64, C64 = K.double(), R.double(), C.double()
    return torch.linalg.solve(lam * C64 + K64.T @ K64, K64.T @ R64).to(K.dtype)


class SecondMoment:
    """Running E[k kᵀ] over rows of key batches, accumulated in float64."""

    def __init__(self, d, device="cpu"):
        self.S = torch.zeros(d, d, dtype=torch.float64, device=device)
        self.n = 0

    def add(self, keys):
        k = keys.reshape(-1, keys.shape[-1]).double()
        self.S += k.T @ k
        self.n += k.shape[0]

    def value(self):
        return self.S / max(1, self.n)


# ---------------------------------------------------------------- CounterFact scoring


def prefers(nll_a, nll_b):
    """1 where completion a is more likely than b (lower mean token NLL), else 0."""
    return (np.asarray(nll_a) < np.asarray(nll_b)).astype(float)


def case_scores(rw, para, neigh):
    """Efficacy / paraphrase / neighbourhood success for one case.

    Each argument is a pair (nll_new, nll_true) of arrays over that case's prompts. Efficacy
    and paraphrase success: the new object beats the true one. Neighbourhood success: on
    other subjects with the same true object, the true object still wins."""
    return {
        "efficacy": float(prefers(*rw).mean()),
        "paraphrase": float(prefers(*para).mean()),
        "neighborhood": float(prefers(neigh[1], neigh[0]).mean()),
    }


def score(es, ps, ns):
    """Harmonic mean of the three success rates (CounterFact's headline 'Score')."""
    v = [es, ps, ns]
    return 0.0 if min(v) <= 0 else len(v) / sum(1 / x for x in v)


def ngram_entropy(text, ns=(2, 3), weights=(2 / 3, 4 / 3)):
    """Weighted mean of the entropy (bits) of the n-gram frequency distributions of a text;
    repetitive, degenerate generations score low (the fluency measure of the ROME paper)."""
    toks = text.split()
    out = []
    for n, w in zip(ns, weights, strict=True):
        grams = Counter(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
        tot = sum(grams.values())
        h = -sum(c / tot * math.log2(c / tot) for c in grams.values()) if tot else 0.0
        out.append(w * h)
    return float(np.mean(out))
