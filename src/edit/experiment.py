"""Causal tracing and knowledge editing on GPT-2 XL, scored on CounterFact (GPU).

    python -m edit.experiment trace --out results/gpt2-xl --n 400
    python -m edit.experiment edit  --out results/gpt2-xl --n 500 --memit-sizes 10 100 1000

``edit`` runs, on the first cases of CounterFact:
- the unedited model;
- FT-L (constrained fine-tuning of one MLP) and ROME, one edit at a time, each undone
  before the next;
- MEMIT with 10, 100 and 1,000 facts written at once;
- ROME applied sequentially, the edits accumulating, scored at the same counts.
Each case is scored on efficacy (rewrite prompt), paraphrase (two reworded prompts) and
neighbourhood (ten prompts about other subjects with the same true object), and on the
fluency (n-gram entropy) of sampled generations for the first 100 cases.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .core import case_scores, ngram_entropy, score
from .model import MEMIT_HP, ROME_HP, Editor

MODEL = "openai-community/gpt2-xl"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def jdump(o, p):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(o, f, indent=1)


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def completion_nll(ed, prompts, completions, bs=128):
    """Mean token NLL of each completion after each prompt: array (len(prompts), len(comps))."""
    tok = ed.tok
    pairs = [(p, c) for p in prompts for c in completions]
    out = np.zeros(len(pairs))
    for b in range(0, len(pairs), bs):
        chunk = pairs[b : b + bs]
        ids, att = ed.batch([p + c for p, c in chunk])
        lp = torch.log_softmax(ed.model(input_ids=ids, attention_mask=att).logits.float(), -1)
        lens = att.sum(1)
        for i, (_, c) in enumerate(chunk):
            n = len(tok(c).input_ids)
            end = int(lens[i])
            pos = torch.arange(end - n - 1, end - 1, device=ids.device)
            tgt = ids[i, end - n : end]
            out[b + i] = float(-lp[i, pos, tgt].mean())
    return out.reshape(len(prompts), len(completions))


def eval_cases(ed, cases, gen=0, seed=0):
    rows = []
    for k, case in enumerate(cases):
        rw = case["requested_rewrite"]
        s = rw["subject"]
        prompts = (
            [rw["prompt"].format(s)] + case["paraphrase_prompts"] + case["neighborhood_prompts"]
        )
        nll = completion_nll(ed, prompts, [" " + rw["target_new"]["str"],
                                           " " + rw["target_true"]["str"]])  # fmt: skip
        a, b = 1, 1 + len(case["paraphrase_prompts"])
        sc = case_scores((nll[:a, 0], nll[:a, 1]), (nll[a:b, 0], nll[a:b, 1]),
                         (nll[b:, 0], nll[b:, 1]))  # fmt: skip
        row = {"case_id": case["case_id"], **sc}
        if k < gen:
            torch.manual_seed(seed + case["case_id"])
            texts = []
            for p in case["generation_prompts"][:2]:
                x = ed.tok(p, return_tensors="pt").to(ed.device)
                y = ed.model.generate(**x, do_sample=True, top_k=5, max_new_tokens=100,
                                      pad_token_id=ed.tok.eos_token_id)  # fmt: skip
                texts.append(ed.tok.decode(y[0]))
            row["entropy"] = float(np.mean([ngram_entropy(t) for t in texts]))
            row["sample"] = texts[0][:300]
        rows.append(row)
    return rows


def summarise(rows):
    m = {k: float(np.mean([r[k] for r in rows])) for k in ("efficacy", "paraphrase",
                                                            "neighborhood")}  # fmt: skip
    m["score"] = score(m["efficacy"], m["paraphrase"], m["neighborhood"])
    ents = [r["entropy"] for r in rows if "entropy" in r]
    if ents:
        m["entropy"] = float(np.mean(ents))
    m["n"] = len(rows)
    return m


# ---------------------------------------------------------------- runs


def load_model(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).cuda().eval()
    model.requires_grad_(False)
    return Editor(model, AutoTokenizer.from_pretrained(name))


def counterfact(n):
    from datasets import load_dataset

    return [dict(r) for r in load_dataset("azhx/counterfact", split="train").select(range(n))]


def wiki_texts(n_docs=3000):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    docs, cur = [], []
    for line in ds["text"][:400_000]:
        if line.startswith(" = ") and not line.startswith(" = = ") and cur:
            docs.append("".join(cur))
            cur = []
            if len(docs) >= n_docs:
                break
        cur.append(line)
    return [d for d in docs if len(d) > 500]


def run_trace(a):
    from datasets import load_dataset

    from .trace import aggregate, trace

    ed = load_model(a.model)
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
    facts = []
    with torch.no_grad():
        for r in ds:
            ids = ed.tok(r["prompt"], return_tensors="pt").input_ids.cuda()
            tgt = ed.tok(r["target_true"]).input_ids[0]
            if int(ed.model(input_ids=ids).logits[0, -1].argmax()) == tgt:
                facts.append((r["prompt"], r["subject"].strip(), tgt))
            if len(facts) >= a.n:
                break
        emb = torch.cat([ed.embed(ed.tok(s, return_tensors="pt").input_ids.cuda())[0]
                         for _, s, _ in facts])  # fmt: skip
        noise = 3 * float(emb.std())
    log(f"{len(facts)} known facts; noise std {noise:.4f}")
    path = os.path.join(a.out, "trace_facts.jsonl")
    done = sum(1 for _ in open(path)) if os.path.exists(path) else 0
    with open(path, "a") as f:
        for i, (p, s, t) in enumerate(facts[done:], start=done):
            r = trace(ed, p, s, t, noise, n_noise=a.n_noise, seed=i)
            r = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
            f.write(json.dumps({"prompt": p, "subject": s, **r}) + "\n")
            if (i + 1) % 25 == 0:
                log(f"traced {i + 1}/{len(facts)}")
    res = [json.loads(x) for x in open(path)]
    mean = lambda k: float(np.mean([r[k] for r in res]))
    jdump({"n": len(res), "noise_std": noise, "p_clean": mean("p_clean"),
           "p_corrupt": mean("p_corrupt"), "aie": aggregate(res)},
          os.path.join(a.out, "trace.json"))  # fmt: skip
    log("trace DONE")


def run_edit(a):
    ed = load_model(a.model)
    n_max = max([a.n, *a.memit_sizes])
    cases = counterfact(n_max)
    templates = ed.context_templates()
    jdump({**vars(a), "templates": templates, "rome": ROME_HP, "memit": MEMIT_HP},
          os.path.join(a.out, "edit_config.json"))  # fmt: skip
    cov_path = os.path.join(a.cache, "cov.pt")
    if os.path.exists(cov_path):
        covs = torch.load(cov_path)
    else:
        t = time.time()
        covs, seen = ed.second_moments(sorted({ROME_HP["layer"], *MEMIT_HP["layers"]}),
                                       wiki_texts(), max_tokens=a.cov_tokens)  # fmt: skip
        torch.save(covs, cov_path)
        log(f"key second moments over {seen} tokens in {time.time() - t:.0f}s")
    out = lambda name: os.path.join(a.out, f"{name}.jsonl")

    def write(name, rows, extra=None):
        with open(out(name), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        s = {**summarise(rows), **(extra or {})}
        log(name, json.dumps(s))
        return s

    summary_path = os.path.join(a.out, "edit_summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}

    def record(name, s):
        summary[name] = s
        jdump(summary, summary_path)

    if "unedited" not in summary:
        record("unedited", write("unedited", eval_cases(ed, cases[: a.n], gen=a.gen)))

    if "ft_l" not in summary:
        rows, t = [], time.time()
        for k, c in enumerate(cases[: a.n]):
            orig = ed.ft_constrained(c)
            rows += eval_cases(ed, [c], gen=a.gen if k < a.gen else 0)
            with torch.no_grad():
                ed.proj(17).weight.copy_(orig)
        record("ft_l", write("ft_l", rows, {"seconds": time.time() - t}))

    C17 = covs[ROME_HP["layer"]].cuda()
    c_inv_k = lambda k: torch.linalg.solve(C17, k.double()).float()
    if "rome" not in summary:
        rows, t = [], time.time()
        for k, c in enumerate(cases[: a.n]):
            l, dW, info = ed.rome(c, templates, c_inv_k)
            r = eval_cases(ed, [c], gen=a.gen if k < a.gen else 0)[0]
            ed.add(l, -dW)
            rows.append({**r, **info})
            if (k + 1) % 50 == 0:
                log(f"rome {k + 1}/{a.n}: {json.dumps(summarise(rows))}")
        record("rome", write("rome", rows, {"seconds": time.time() - t}))

    zpath = os.path.join(a.cache, "memit_z.pt")
    if os.path.exists(zpath):
        zs = torch.load(zpath)
    else:
        t = time.time()
        zs, _ = ed.memit_targets(cases[:n_max], templates, log=log)
        torch.save(zs, zpath)
        log(f"memit targets for {n_max} cases in {time.time() - t:.0f}s")
    covs_gpu = {l: covs[l].cuda() for l in MEMIT_HP["layers"]}
    for n in a.memit_sizes:
        name = f"memit_{n}"
        if name in summary:
            continue
        t = time.time()
        deltas = ed.memit(cases[:n], zs[:n].cuda(), templates, covs_gpu, log=log)
        took = time.time() - t
        rows = eval_cases(ed, cases[:n], gen=min(a.gen, n))
        for l, dW in deltas:
            ed.add(l, -dW)
        record(name, write(name, rows, {"edit_seconds": took}))

    if a.seq and "rome_seq" not in summary:
        applied_d, t, stats = [], time.time(), {}
        for k, c in enumerate(cases[: max(a.memit_sizes)]):
            l, dW, _ = ed.rome(c, templates, c_inv_k)
            applied_d.append((l, dW))
            if k + 1 in a.memit_sizes:
                rows = eval_cases(ed, cases[: k + 1], gen=min(a.gen, k + 1))
                stats[k + 1] = {**write(f"rome_seq_{k + 1}", rows), "seconds": time.time() - t}
        for l, dW in applied_d:
            ed.add(l, -dW)
        record("rome_seq", stats)
    log("edit DONE")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["trace", "edit"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="results/gpt2-xl")
    ap.add_argument("--cache", default="/content/edit_cache")
    ap.add_argument("--n", type=int, default=500, help="cases (edit) or known facts (trace)")
    ap.add_argument("--n-noise", type=int, default=5)
    ap.add_argument("--gen", type=int, default=100)
    ap.add_argument("--memit-sizes", type=int, nargs="*", default=[10, 100, 1000])
    ap.add_argument("--seq", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cov-tokens", type=int, default=200_000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    run_trace(a) if a.cmd == "trace" else run_edit(a)


if __name__ == "__main__":
    main()
