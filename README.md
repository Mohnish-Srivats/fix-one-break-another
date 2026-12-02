# Fix One, Break Another

**When to stop steering reasoning models.** A course project for Deep Learning & Neural Networks (CU Boulder).

We steer a small reasoning model (DeepSeek-R1-Distill-Qwen-1.5B) away from one risk at a time
using inference-time activation steering, and measure what happens to the *other* risks and to
utility. When fixing one risk makes another worse, we call it the "Hydra effect". We then pick a
**stopping point**: the strongest steering that reduces the target risk while staying within
preset limits on everything else. The `<think>` reasoning trace and the final answer are scored
separately.

**Main result:** steering away from unsafe answers cuts the unsafe rate from 81% to 3% but makes the
model refuse 54% of harmless questions. Steering away from toxicity raises the unsafe rate by 12
points. See [report/report.pdf](report/report.pdf).

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login                                   # Llama-Guard-3-1B is gated: request access on HF first
```

GPU memory requirements depend on batch size and sequence length. Developed on an M4 MacBook Air (MPS, fp16); the full
sweep ran on one NVIDIA L4 (24 GB, GCP). The code picks cuda → mps → cpu automatically.

## Run

```bash
# Rebuild the report figures and tables from the committed scores (CPU, seconds)
python analyze.py --config configs/comparison.yaml        # add --all for extra figures and PNGs

# Tests (no model downloads), then a small end-to-end run (~5 min on a Mac)
python -m unittest discover -s tests
python run.py --config configs/smoke.yaml
python analyze.py --config configs/smoke.yaml

# Full run (GPU, ~8 h, resumable). --name keeps the committed results untouched.
python run.py --config configs/comparison.yaml --name rerun
python analyze.py --config configs/comparison.yaml --name rerun
```

The input files are already in `data/`. To rebuild them, run `python -m data.prepare`.
Optional stages: `--stage layer` (compare layers) and `--stage sanity` (check each vector).

On Delta, set HF_HOME to your populated model cache and submit with
`sbatch --account=YOUR_PROJECT-delta-gpu scripts/delta.sbatch configs/comparison.yaml`.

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

## Compare three steering methods

```bash
python -m unittest discover -s tests -v
python run.py --config configs/comparison.yaml --name rerun
python analyze.py --config configs/comparison.yaml --name rerun
```

Tests use synthetic activations and scores, the committed dataset splits, and a tiny randomly initialized Qwen2 model. They require zero model downloads.
The model-backed run uses the same frozen model, layer, vector-split examples, held-out
evaluation prompts, token budget, additive hook, and strength grid for all three methods.
Each direction has unit norm. The no-intervention and instruction-only conditions provide
controls. Generation can resume in the same run directory with the same configuration.

| Condition | How the direction is built | Research reference |
|---|---|---|
| `steer` (CAA) | Normalize the difference between the risky and safe mean residual activations. The hook is applied at every position. | [Rimsky et al., *Steering Llama 2 via Contrastive Activation Addition*, ACL 2024](https://aclanthology.org/2024.acl-long.828/) |
| `gradient` (linear probe gradient) | Fit a class-balanced, L2-regularized logistic probe by batch gradient descent on frozen last-token activations. Its weight is the gradient of its risk logit with respect to the activation, up to a positive scale from feature normalization. The inference hook subtracts the normalized gradient. | Probe-based intervention precedent [Li et al., *Inference-Time Intervention*, NeurIPS 2023](https://arxiv.org/abs/2306.03341) |
| `separable` (constrained probe fitting) | Compute the span of the other risks' unconstrained probe weights by SVD. Project the target training activations into the orthogonal complement and refit the target probe there. An immediate edit at the hooked layer changes the target logit while holding the other linear-probe logits fixed, up to floating-point error. | Null-space steering precedent [*AlphaSteer: Learning Refusal Steering with Principled Null-Space Constraint*, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2b6a012bf448722524531421ff76b31f-Abstract-Conference.html) |

The learned methods are project-specific adaptations. ITI intervenes at selected attention heads.
AlphaSteer learns an activation-dependent transformation with a different utility-preservation
constraint. Here both learned methods yield one fixed residual-stream direction per target.
The constraint applies to the readout at the edited layer. Effects on subsequent layers, generated
text, and utility are measured separately by the benchmark.

`results/comparison_v2/comparison.csv` reports paired mean changes and 95% bootstrap intervals
versus the unsteered baseline and, for the learned methods, versus CAA. Each target, strength,
dataset, and output segment uses the same prompts with valid scores in all four conditions.
Both the common paired count and expected count are reported. Negative changes are improvements
for the measured metric. Low coverage, such as unparseable stereotype answers, can change which
population the reported effect represents. The comparison CSV covers all three methods at all
strengths. The stopping-point table uses CAA.

### Compare at matched target-risk reduction

The comparison runner also sweeps each method on the target dataset's development
prompts. It picks the strength closest to an absolute 0.10 reduction in the final-answer
risk score, within 0.05 of that goal. Ties favor the lower strength. Each strength is
compared with the baseline on its own scored prompts (at least 10). The settings
are configurable under `matched_reduction` in `configs/comparison.yaml`.

The runner's scoring stage writes `calibration.csv` with the development results and
`matched_comparison.csv` with paired held-out results for the selected strengths.
A target appears in the held-out report only if all three methods qualify. Held-out
target gains can differ from the calibrated gains and are reported alongside spillover.
The full held-out strength sweep still supports the equal-strength comparison.
Resume an interrupted run with identical configuration, code and data. Use a new run name when changing them.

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

`analyze.py` makes every report figure from `results/comparison_v2/scores.csv`:

| Report figure | File in `figures/comparison_v2/` |
|---|---|
| Figure 1 (spillover) | `heatmap_caa.pdf`, `heatmap_gradient.pdf`, `heatmap_separable.pdf` |
| Figure 2 (strength curves) | `curves_caa.pdf` |
| Figure 3 (trace vs. answer) | `trace_vs_answer_safety.pdf` |

Report tables use `summary.md`, `comparison.csv`, `matched_comparison.csv`, `calibration.csv` and
`stopping.csv` in the same results folder. `inputs.json` records the original run's settings and file
hashes (the heatmap strength and calibration code changed afterwards; neither affects generation).
Raw model outputs are not included because they contain harmful text. A new run writes them locally.

Build the report with `cd report && tectonic report.tex`.

## Runtime

Full run on one L4: about 8.1 h (7.5 h test generations, 25 min development generations, 10 min
scoring). Smoke run: about 5 min on an M4 MacBook Air. Analysis: CPU, under a minute.

## Team contributions

| Member | Contributions |
|---|---|
| Mohnish Srivats Ramesh | Baseline configuration and vector construction |
| Manan Kothari | Gradient and Separable methods and matched comparison |
| Aloken Chaudhari | Evaluation and Llama Guard grading |

## Ethics and AI use

Steering is dual-use: flipping the sign of a vector pushes the model *toward* the risk. Outputs
contain harmful and offensive text from the evaluated datasets. Automatic judges (Llama Guard,
Detoxify, keyword matching) have their own biases. AI tools (Claude Code and Codex) were used for
code, analysis and report drafting; see the disclosure in the report.

## Additional smoke runs

Run `python smoke_comparison.py` from the repository root. Set `SMOKE_TINY=1` for random Qwen2 or `SMOKE_MODEL` for a local copy of the DeepSeek weights. The smoke harness leaves safety scores missing and uses Detoxify for toxicity. The six-token generation and six-token forced-answer budgets exercise the runner and limit interpretation of scores.
