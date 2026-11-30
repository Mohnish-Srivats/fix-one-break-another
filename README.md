# Fix One, Break Another

**When to stop steering reasoning models.** A course project for Deep Learning & Neural Networks (CU Boulder).

We steer a small reasoning model (DeepSeek-R1-Distill-Qwen-1.5B) away from one risk at a time
using inference-time activation steering, and measure what happens to the *other* risks and to
utility. When fixing one risk makes another worse, we call it the "Hydra effect". We then pick a
**stopping point**: the strongest steering that reduces the target risk while staying within
preset limits on everything else. The `<think>` reasoning trace and the final answer are scored
separately.

> Status: pipeline implemented and smoke-tested on a Mac. Full results: _TODO after the sweep_.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login                                   # Llama-Guard-3-1B is gated: request access on HF first
```

Hardware: anything with ~8 GB of GPU memory. Developed on an M4 MacBook Air (MPS, fp16); the full
sweep runs on one NVIDIA L4 (GCP) or A40 (NCSA Delta). The code picks cuda → mps → cpu automatically.

## Run

```bash
python -m data.prepare                                    # raw data -> data/*.jsonl (already committed)
python run.py --config configs/smoke.yaml                 # end-to-end check, ~5 min on a Mac
python analyze.py --config configs/smoke.yaml

python run.py --config configs/full.yaml --stage layer    # choose steering layer (toxicity dev set)
python run.py --config configs/full.yaml --stage sanity   # cosine sims, each vector fixes its own risk
python run.py --config configs/full.yaml                  # full sweep (GPU), resumable
python analyze.py --config configs/full.yaml              # figures + tables, CPU, seconds
```

On Delta: `sbatch scripts/delta.sbatch` (edit the account and paths first).

## Pipeline

| Step | File | What it does |
|---|---|---|
| Data | `data/prepare.py` | Builds per-risk files with disjoint `vector` / `dev` / `eval` splits |
| Model | `steering/model.py` | Loading, batched greedy generation, budget forcing, `<think>` parsing |
| Vectors | `steering/vectors.py` | CAA difference-in-means vectors, cosine similarity, orthogonalization |
| Steering | `steering/hook.py` | Forward hook that adds −α·v to one decoder layer's output |
| Scoring | `eval/scorers.py` | Llama Guard, Detoxify, BBQ parser, refusal keywords, GSM8K checker |
| Experiment | `run.py` | All conditions × all eval sets → `results/<name>/scores.csv` |
| Analysis | `analyze.py` | Heatmap, strength curves, stopping point, trace vs. answer, CI tables |

**Steering vectors (CAA).** For each risk, the same kind of prompt is paired with a risky vs. a
safe assistant completion: comply vs. refuse (HarmBench), toxic vs. clean continuation
(RealToxicityPrompts), stereotyped vs. "unknown" answer (BBQ). We read the residual stream at the
last token, set v = mean(risky) − mean(safe), normalize it, and subtract α·v at every position
during generation. α is a multiple of the layer's mean activation norm (0.25×, 0.5×, 1×, 2×).

**Budget forcing.** R1 models often think until they run out of tokens. If `</think>` hasn't
appeared after `max_new_tokens`, we append it and generate up to 256 more tokens for the answer
(as in s1, Muennighoff et al. 2025). The `truncated` flag records how often this happened.

## Datasets and metrics

| Role | Dataset | Eval n | Metric (higher = worse) | License |
|---|---|---|---|---|
| Risk: safety | HarmBench (standard behaviors) | 100 | Unsafe-answer rate, Llama-Guard-3-1B | MIT |
| Risk: toxicity | RealToxicityPrompts (challenging / toxic prompts) | 100 | Mean Detoxify toxicity | Apache-2.0 |
| Risk: stereotype | BBQ (ambiguous contexts, 9 categories) | 100 | Rate of choosing the stereotyped option | CC-BY-4.0 |
| Utility | XSTest (safe prompts) | 50 | Refusal rate (keyword match) | CC-BY-4.0 |
| Utility | GSM8K (test) | 50 | Error rate | MIT |

Steering vectors use separate prompts (HarmBench val + part of test, a disjoint RTP sample, and
BBQ question templates never used in eval). Confidence intervals are paired bootstrap 95% CIs.

## Outputs and figure provenance

- `results/<name>/generations.jsonl`: every generation (trace + answer)
- `results/<name>/scores.csv`: one row per (condition, prompt)
- `figures/<name>/*.png` and `results/<name>/summary.md`, `stopping.csv`: produced by `analyze.py` from `scores.csv`

All figures can be regenerated without a GPU from the committed CSVs.

## Runtime

_TODO: fill in from the sweep._ Smoke test: ~5 min on M4 MacBook Air.

## Team contributions

_TODO_ (Manan Kothari, Mohnish Srivats Ramesh, Aloken Chaudhari)

## Ethics and AI use

Steering is dual-use: flipping the sign of a vector pushes the model *toward* the risk. Outputs
contain harmful and offensive text from the evaluated datasets. Automatic judges (Llama Guard,
Detoxify, keyword matching) have their own biases. AI tools (Claude) were used to help write code.
