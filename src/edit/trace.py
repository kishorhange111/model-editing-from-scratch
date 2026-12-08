"""Causal tracing (Meng et al. 2022): where in the network is a fact recalled?

Run a factual prompt three ways:
1. clean: record every hidden state;
2. corrupted: add Gaussian noise to the subject's token embeddings, so the model no longer
   recognises the subject and the probability p* of the true object drops;
3. corrupted-with-restoration: as 2, but copy one clean state back in, at one token and
   one layer. If that restores p*, the state carried the information that mattered.

The indirect effect of a state is p*(restored) − p*(corrupted). Three kinds of state:
the residual stream after a block ("hidden"), and the outputs of the MLP or attention
sublayers, restored over a window of consecutive layers centred on the layer.
"""

from __future__ import annotations

import numpy as np
import torch

from .model import _first, _replace_first

KINDS = ("hidden", "mlp", "attn")
CATEGORIES = ("first_subject", "middle_subject", "last_subject", "first_after", "further",
              "last")  # fmt: skip


def categories(T, s0, s1):
    """Token positions of each category, for a prompt of T tokens, subject at [s0, s1)."""
    return {
        "first_subject": [s0],
        "middle_subject": list(range(s0 + 1, s1 - 1)),
        "last_subject": [s1 - 1],
        "first_after": [s1] if s1 < T - 1 else [],
        "further": list(range(s1 + 1, T - 1)),
        "last": [T - 1],
    }


def _modules(ed, kind, l, L, window):
    if kind == "hidden":
        return [(l, ed.layers[l])]
    lo, hi = max(0, l - window // 2), min(L, l + window - window // 2)
    get = ed.mlp if kind == "mlp" else ed.attn
    return [(j, get(j)) for j in range(lo, hi)]


@torch.no_grad()
def trace(ed, prompt, subject, target_id, noise_std, n_noise=5, window=10, seed=0):
    model, tok, dev = ed.model, ed.tok, ed.device
    ids = tok(prompt).input_ids
    T, L = len(ids), len(ed.layers)
    pre = prompt[: prompt.index(subject)]
    # "The mother tongue of " would end in a lone-space token; the subject token carries it
    s0 = len(tok(pre.rstrip()).input_ids) if pre.strip() else 0
    s1 = len(tok(pre + subject).input_ids)
    x = torch.tensor([ids], device=dev)

    clean = {k: {} for k in KINDS}
    hooks = []
    for l in range(L):
        for kind, mod in (("hidden", ed.layers[l]), ("mlp", ed.mlp(l)), ("attn", ed.attn(l))):

            def keep(m, a, o, kind=kind, l=l):
                clean[kind][l] = _first(o)[0].clone()

            hooks.append(mod.register_forward_hook(keep))
    try:
        p_clean = float(model(input_ids=x).logits[0, -1].float().softmax(-1)[target_id])
    finally:
        for h in hooks:
            h.remove()

    g = torch.Generator(device="cpu").manual_seed(seed)
    d = ed.embed.weight.shape[1]
    noise = (torch.randn(n_noise, s1 - s0, d, generator=g) * noise_std).to(dev)

    def corrupt(rows):
        nz = noise[torch.arange(rows, device=dev) % n_noise]

        def hook(m, a, o):
            o = o.clone()
            o[:, s0:s1] += nz.to(o.dtype)
            return o

        return ed.embed.register_forward_hook(hook)

    h = corrupt(n_noise)
    try:
        lg = model(input_ids=x.expand(n_noise, T)).logits[:, -1].float()
        p_corrupt = float(lg.softmax(-1)[:, target_id].mean())
    finally:
        h.remove()

    rows = T * n_noise
    pos = torch.arange(rows, device=dev) // n_noise  # row r restores token r // n_noise
    ar = torch.arange(rows, device=dev)
    out = {}
    for kind in KINDS:
        grid = np.zeros((L, T))
        for l in range(L):
            hs = [corrupt(rows)]
            for j, mod in _modules(ed, kind, l, L, window):

                def restore(m, a, o, j=j, src=clean[kind]):
                    y = _first(o).clone()
                    y[ar, pos] = src[j][pos].to(y.dtype)
                    return _replace_first(o, y)

                hs.append(mod.register_forward_hook(restore))
            try:
                lg = model(input_ids=x.expand(rows, T)).logits[:, -1].float()
            finally:
                for hh in hs:
                    hh.remove()
            grid[l] = lg.softmax(-1)[:, target_id].view(T, n_noise).mean(1).cpu().numpy()
        out[kind] = grid
    return {"p_clean": p_clean, "p_corrupt": p_corrupt, "T": T, "s0": s0, "s1": s1, **out}


def aggregate(results):
    """Average indirect effect per kind × category × layer, over facts."""
    agg = {}
    for kind in KINDS:
        sums = {c: [] for c in CATEGORIES}
        for r in results:
            cats = categories(r["T"], r["s0"], r["s1"])
            ie = np.asarray(r[kind]) - r["p_corrupt"]
            for c, ps in cats.items():
                if ps:
                    sums[c].append(ie[:, ps].mean(1))
        agg[kind] = {c: np.mean(v, 0).tolist() for c, v in sums.items() if v}
    return agg
