# Model editing from scratch

Where does a transformer store a fact, and can we rewrite it in place? This repository
implements, from first principles, **causal tracing** (locating factual recall in GPT-2 XL),
**ROME** (a rank-one, covariance-weighted update to one MLP), **MEMIT** (many facts
written at once, spread over five MLPs), and a constrained fine-tuning baseline, all scored
on CounterFact for efficacy, generalisation to paraphrases, specificity on neighbouring
subjects, and fluency.

## Results

All runs use GPT-2 XL (1.5B parameters, 48 layers) on one L4 on Colab, with fp32
weights. The key covariance for ROME and MEMIT is estimated from 204k WikiText-103
tokens. Files are in [`results/gpt2-xl/`](results/gpt2-xl).

### Causal tracing: facts are recalled by mid-layer MLPs at the subject's last token

On 300 CounterFact facts the model gets right, the true object has probability 0.377.
Adding noise to the subject's embeddings drops it to 0.047. Restoring one clean state
measures how much of that drop it explains (its average indirect effect, AIE):

- **MLP outputs at the last subject token** peak at **layer 17** (AIE 0.065), in the
  middle of the network. That is the layer ROME edits, and it is the same pattern the
  ROME paper reports.
- The **residual stream at the last subject token** carries the fact from early layers
  until about layer 13 (AIE 0.124). After that, the information is read out at the
  **last token** (residual AIE 0.33 by the final layer).
- **Attention at the last token** matters late (peak at layer 32, AIE 0.113). Attention
  moves the recalled fact from the subject position to the prediction position. It
  does not store it.

### Editing on CounterFact

Each case asks the model to believe a counterfactual, e.g. that the mother tongue of
Danielle Darrieux is English, not French. *Efficacy*: the new object beats the old one
on the rewrite prompt. *Paraphrase*: the same on two reworded prompts. *Neighborhood*:
for ten prompts about *other* subjects with the same true object, the old object still
wins (specificity). *Score* is the harmonic mean of the three. *Fluency* is the n-gram
entropy of sampled generations.

| method | facts scored | efficacy | paraphrase | neighborhood | score | fluency (entropy) | edit time |
|---|---|---|---|---|---|---|---|
| GPT-2 XL, unedited | 300 | 21.0% | 24.2% | 78.1% | **0.295** | 6.11 | — |
| FT-L (constrained fine-tune of layer 17's MLP), one fact at a time | 300 | 79.0% | 38.7% | 69.6% | **0.567** | 6.10 | 4.5 s / fact |
| ROME, one fact at a time | 300 | 94.0% | 77.3% | 77.4% | **0.822** | 6.05 | 6.5 s / fact |
| MEMIT, 10 facts in one edit | 10 | 100.0% | 80.0% | 70.0% | **0.816** | 6.03 | 10 s total |
| MEMIT, 100 facts in one edit | 100 | 96.0% | 89.0% | 77.6% | **0.869** | 6.15 | 59 s total |
| ROME applied sequentially, after 10 edits | 10 | 100.0% | 85.0% | 69.0% | **0.827** | 5.99 | 104 s |
| ROME applied sequentially, after 100 edits | 100 | 94.0% | 87.0% | 75.2% | **0.847** | 5.89 | 1117 s |

**What this shows**

- **ROME rewrites a fact in about 6 seconds with one rank-one update.** It succeeds
  on 94% of rewrite prompts and generalizes to 77% of paraphrases, against 39% for
  fine-tuning the same MLP. Specificity is close to the unedited model (77.4% vs 78.1%).
  FT-L memorizes the prompt instead of the fact, and it damages neighboring subjects more
  (69.6%).
- **MEMIT writes 100 facts in one 59-second edit**, spread over layers 13–17. It is the
  best method on this test (score 0.869: 96% efficacy, 89% paraphrase, 77.6%
  neighborhood). That is about 0.6 seconds per fact, against about 6 for ROME.
- **Sequential ROME holds up at 100 edits** (score 0.847), but its specificity falls from
  77% to 75% and its fluency entropy from 6.05 to 5.89. Edits stacked on one layer start
  to interfere. MEMIT's one batched least-squares solve avoids that.
- Fluency barely moves for any method at these sizes (entropy 5.9–6.2).

**Not run.** MEMIT at 1,000 facts and sequential ROME to 1,000 edits were cut to stay
within the GPU budget. The code supports both (`--memit-sizes 10 100 1000`).
