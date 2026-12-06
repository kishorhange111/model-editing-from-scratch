# Model editing from scratch

Where does a transformer store a fact, and can we rewrite it in place? This repository
implements, from first principles, **causal tracing** (locating factual recall in GPT-2 XL),
**ROME** (a rank-one, covariance-weighted update to one MLP), **MEMIT** (thousands of facts
written at once, spread over five MLPs), and a constrained fine-tuning baseline, all scored
on CounterFact for efficacy, generalisation to paraphrases, specificity on neighbouring
subjects, and fluency.

Results are added once the GPU runs finish.
