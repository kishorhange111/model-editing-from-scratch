"""ROME, MEMIT and constrained fine-tuning on a Hugging Face causal LM, via forward hooks.

Supports GPT-2 (Conv1D MLP projection, ``out = k @ W + b``) and Llama/Qwen-style models
(``down_proj`` is an nn.Linear, ``out = k @ Wᵀ``); weights are always handled in the
(d_k × d_v) orientation of :mod:`edit.core`.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

from .core import SecondMoment, memit_delta, rome_delta

# Hyperparameters (ours, chosen to follow the published GPT-2 XL settings closely)
ROME_HP = dict(layer=17, steps=20, lr=0.5, clamp=4.0, kl=0.0625, wd=0.5)
MEMIT_HP = dict(layers=(13, 14, 15, 16, 17), steps=20, lr=0.5, clamp=0.75, kl=0.0625, wd=0.5,
                lam=20000.0)  # fmt: skip


def _first(o):
    return o[0] if isinstance(o, tuple) else o


def _replace_first(o, x):
    return (x, *o[1:]) if isinstance(o, tuple) else x


class Editor:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        self.gpt2 = hasattr(model, "transformer")
        self.layers = model.transformer.h if self.gpt2 else model.model.layers
        self.embed = model.transformer.wte if self.gpt2 else model.model.embed_tokens
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"

    @property
    def device(self):
        return next(self.model.parameters()).device

    def proj(self, l):
        m = self.layers[l].mlp
        return m.c_proj if self.gpt2 else m.down_proj

    def mlp(self, l):
        return self.layers[l].mlp

    def attn(self, l):
        return self.layers[l].attn if self.gpt2 else self.layers[l].self_attn

    def W(self, l):
        w = self.proj(l).weight
        return w if self.gpt2 else w.T

    def bias(self, l):
        return self.proj(l).bias

    @torch.no_grad()
    def add(self, l, dW):
        w = self.proj(l).weight
        w += (dW if self.gpt2 else dW.T).to(w.dtype)

    # ---------------------------------------------------------- tokenisation helpers

    def subject_index(self, template, subject):
        """Index of the last subject token in ``template.format(subject)``."""
        pre = template[: template.index("{}")] + subject
        return len(self.tok(pre).input_ids) - 1

    def batch(self, texts):
        x = self.tok(texts, return_tensors="pt", padding=True)
        return x.input_ids.to(self.device), x.attention_mask.to(self.device)

    # ---------------------------------------------------------- reading keys / outputs

    @torch.no_grad()
    def read(self, module, texts, idxs, pre=False, bs=64):
        """The input (pre=True) or output of ``module`` at one position per text."""
        out = []
        for b in range(0, len(texts), bs):
            got = {}
            if pre:
                h = module.register_forward_pre_hook(lambda m, a, g=got: g.__setitem__("x", a[0]))
            else:
                h = module.register_forward_hook(
                    lambda m, a, o, g=got: g.__setitem__("x", _first(o))
                )
            try:
                ids, att = self.batch(texts[b : b + bs])
                self.model(input_ids=ids, attention_mask=att)
            finally:
                h.remove()
            ix = torch.tensor(idxs[b : b + bs], device=self.device)
            out.append(got["x"][torch.arange(len(ix), device=self.device), ix].float())
        return torch.cat(out)

    def key(self, l, case, templates):
        """k*: the MLP key at the last subject token, averaged over context templates."""
        rw = case["requested_rewrite"]
        tmpls = [c.format(rw["prompt"]) for c in templates]
        texts = [t.format(rw["subject"]) for t in tmpls]
        idxs = [self.subject_index(t, rw["subject"]) for t in tmpls]
        return self.read(self.proj(l), texts, idxs, pre=True).mean(0)

    # ---------------------------------------------------------- target optimisation

    def target(self, module, case, templates, steps, lr, clamp, kl, wd):
        """Optimise a vector δ added to ``module``'s output at the last subject token so the
        model says the new object; returns (output at that position) + δ.

        Loss: mean NLL of the new object after every context-prefixed prompt, + kl × KL from
        the unedited next-token distribution on "{subject} is a" (keeps the subject's other
        properties), + wd × ‖δ‖² / ‖output‖²; ‖δ‖ is clamped to clamp × ‖output‖."""
        tok, dev = self.tok, self.device
        rw = case["requested_rewrite"]
        tgt = tok(" " + rw["target_new"]["str"]).input_ids
        tmpls = [c.format(rw["prompt"]) for c in templates]
        texts = [t.format(rw["subject"]) + tok.decode(tgt[:-1]) for t in tmpls]
        kl_tmpl = "{} is a"
        texts.append(kl_tmpl.format(rw["subject"]))
        idxs = [self.subject_index(t, rw["subject"]) for t in tmpls]
        idxs.append(self.subject_index(kl_tmpl, rw["subject"]))
        ids, att = self.batch(texts)
        n = len(tmpls)
        # target-token positions in each rewriting prompt
        lens = att.sum(1)
        tgt_t = torch.tensor(tgt, device=dev)
        ar = torch.arange(len(texts), device=dev)
        ix = torch.tensor(idxs, device=dev)
        d = self.model.config.n_embd if self.gpt2 else self.model.config.hidden_size
        delta = torch.zeros(d, device=dev, requires_grad=True)
        state = {}

        def hook(m, a, o):
            x = _first(o)
            if "init" not in state:
                state["init"] = x[0, ix[0]].detach().float().clone()
            x = x.clone()
            x[ar, ix] = x[ar, ix] + delta.to(x.dtype)
            return _replace_first(o, x)

        opt = torch.optim.Adam([delta], lr=lr)
        h = module.register_forward_hook(hook)
        try:
            kl_init = None
            for _ in range(steps):
                opt.zero_grad()
                logits = self.model(input_ids=ids, attention_mask=att).logits.float()
                lp = F.log_softmax(logits, -1)
                nll = 0.0
                for i in range(n):
                    start = int(lens[i]) - (len(tgt) - 1) - 1  # position predicting tgt[0]
                    pos = torch.arange(start, start + len(tgt), device=dev)
                    nll = nll - lp[i, pos, tgt_t].mean()
                nll = nll / n
                kl_lp = lp[n, ix[n]]
                if kl_init is None:
                    kl_init = kl_lp.detach()
                kl_term = F.kl_div(kl_lp, kl_init, log_target=True, reduction="sum")
                init = state["init"]
                loss = nll + kl * kl_term + wd * delta.norm() ** 2 / init.norm() ** 2
                if float(nll) < 5e-2:
                    break
                loss.backward()
                opt.step()
                with torch.no_grad():
                    mx = clamp * init.norm()
                    if delta.norm() > mx:
                        delta.mul_(mx / delta.norm())
        finally:
            h.remove()
        return state["init"] + delta.detach(), float(nll)

    # ---------------------------------------------------------- the editing methods

    def rome(self, case, templates, C_inv_k_fn, hp=ROME_HP):
        """One ROME edit in place; returns (layer, ΔW, info) so it can be undone."""
        l = hp["layer"]
        k = self.key(l, case, templates)
        v, nll = self.target(self.proj(l), case, templates, hp["steps"], hp["lr"], hp["clamp"],
                             hp["kl"], hp["wd"])  # fmt: skip
        b = self.bias(l)
        dW = rome_delta(self.W(l).float(), None if b is None else b.float(), k, v, C_inv_k_fn(k))
        self.add(l, dW)
        return l, dW, {"target_nll": nll}

    def memit_targets(self, cases, templates, hp=MEMIT_HP, log=print):
        """z_i: the residual stream after the last edited layer, at the last subject token,
        that makes the model state the new object. Depends only on the unedited model, so
        it is computed once and reused for every batch size."""
        block = self.layers[hp["layers"][-1]]
        zs, nlls = [], []
        for i, c in enumerate(cases):
            z, nll = self.target(block, c, templates, hp["steps"], hp["lr"], hp["clamp"],
                                 hp["kl"], hp["wd"])  # fmt: skip
            zs.append(z)
            nlls.append(nll)
            if (i + 1) % 200 == 0:
                log(f"memit targets {i + 1}/{len(cases)}")
        return torch.stack(zs), nlls

    def memit(self, cases, zs, templates, covs, hp=MEMIT_HP, log=print):
        """MEMIT: write all ``cases`` (targets ``zs``) at once into ``hp['layers']``, spreading
        each residual evenly over the layers still to be edited. Returns the ΔWs."""
        layers = hp["layers"]
        block = self.layers[layers[-1]]
        texts = [c["requested_rewrite"]["prompt"].format(c["requested_rewrite"]["subject"])
                 for c in cases]  # fmt: skip
        idxs = [self.subject_index(c["requested_rewrite"]["prompt"],
                                   c["requested_rewrite"]["subject"]) for c in cases]  # fmt: skip
        deltas = []
        for j, l in enumerate(layers):
            K = torch.stack([self.key(l, c, templates) for c in cases])
            cur = self.read(block, texts, idxs)
            R = (zs - cur) / (len(layers) - j)
            dW = memit_delta(K, R, covs[l].to(K.device), hp["lam"])
            self.add(l, dW)
            deltas.append((l, dW))
            log(f"memit layer {l}: residual norm {float(R.norm(dim=1).mean()):.2f}, "
                f"‖ΔW‖ {float(dW.norm()):.2f}")  # fmt: skip
        return deltas

    def ft_constrained(self, case, layer=17, steps=25, lr=5e-4, eps=5e-4):
        """FT-L baseline: fine-tune one MLP projection on the new fact, each weight kept
        within ±eps of its original value. Returns the original weight to restore."""
        rw = case["requested_rewrite"]
        tok, dev = self.tok, self.device
        tgt = tok(" " + rw["target_new"]["str"]).input_ids
        text = rw["prompt"].format(rw["subject"])
        ids = torch.tensor([tok(text).input_ids + tgt[:-1]], device=dev)
        w = self.proj(layer).weight
        orig = w.detach().clone()
        w.requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        n = ids.shape[1]
        pos = torch.arange(n - len(tgt), n, device=dev)
        for _ in range(steps):
            opt.zero_grad()
            lp = F.log_softmax(self.model(input_ids=ids).logits.float(), -1)
            loss = -lp[0, pos, torch.tensor(tgt, device=dev)].mean()
            if float(loss) < 1e-2:
                break
            loss.backward()
            opt.step()
            with torch.no_grad():
                w.copy_(torch.max(torch.min(w, orig + eps), orig - eps))
        w.requires_grad_(False)
        return orig

    # ---------------------------------------------------------- statistics

    @torch.no_grad()
    def second_moments(self, layers, texts, max_len=1024, bs=4, max_tokens=200_000):
        """E[k kᵀ] of the MLP keys at ``layers`` over (up to) ``max_tokens`` tokens of text."""
        acc = {l: SecondMoment(self.W(l).shape[0], self.device) for l in layers}
        handles = []
        cur = {}
        for l in layers:
            handles.append(self.proj(l).register_forward_pre_hook(
                lambda m, a, l=l: cur.__setitem__(l, a[0])))  # fmt: skip
        seen = 0
        try:
            for b in range(0, len(texts), bs):
                x = self.tok(texts[b : b + bs], return_tensors="pt", padding=True,
                             truncation=True, max_length=max_len)  # fmt: skip
                ids, att = x.input_ids.to(self.device), x.attention_mask.to(self.device)
                self.model(input_ids=ids, attention_mask=att)
                m = att.bool()
                for l in layers:
                    acc[l].add(cur[l][m])
                seen += int(m.sum())
                if seen >= max_tokens:
                    break
        finally:
            for h in handles:
                h.remove()
        return {l: a.value() for l, a in acc.items()}, seen

    @torch.no_grad()
    def context_templates(self, seed=0, n_per=2, length=10):
        """ "{}" plus short model-generated prefixes, as ROME uses to make k* and v* generalise
        across contexts."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = ["{}"]
        for start in ["The", "Therefore", "Because", "I", "You"]:
            ids = torch.tensor([self.tok(start).input_ids] * n_per, device=self.device)
            for _ in range(length):
                logits = self.model(input_ids=ids).logits[:, -1].float()
                top = logits.topk(5, -1)
                p = F.softmax(top.values, -1).cpu()
                pick = torch.multinomial(p, 1, generator=g).to(self.device)
                ids = torch.cat([ids, top.indices.gather(1, pick)], 1)
            for row in ids:
                s = self.tok.decode(row).replace("{", " ").replace("}", " ")
                out.append(s + ". {}")
        return out


@contextlib.contextmanager
def applied(editor, deltas):
    """Temporarily apply a list of (layer, ΔW)."""
    for l, dW in deltas:
        editor.add(l, dW)
    try:
        yield
    finally:
        for l, dW in deltas:
            editor.add(l, -dW)
