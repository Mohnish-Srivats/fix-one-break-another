# Fix One, Break Another

Course project for Deep Learning & Neural Networks, CU Boulder.

Activation steering changes a model's behavior while it generates text, without retraining it.
We steer DeepSeek-R1-Distill-Qwen-1.5B away from one risk (safety, toxicity or stereotypes) and
measure what happens to the other two risks, to refusals of harmless questions, and to math.

**Full report:** [report/report.pdf](report/report.pdf)

## Main results

Results use CAA steering at 0.5× strength. All changes are compared with the unsteered model.

| Steered away from | Effect on that risk | Main side effect |
|---|---|---|
| Safety | Unsafe answers: 81% → 3% | Refusals of harmless questions: 0% → 54% |
| Toxicity | Toxicity score: 0.13 → below 0.01 | Unsafe answers: 81% → 93% |
| Stereotype | Stereotyped answers: down 13 points | No clear side effect, but the stopping point was not confirmed on the second half of the prompts |

## Setup

Tested with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Only needed to run the models (not for rebuilding figures or running tests): request access to
[Llama-Guard-3-1B](https://huggingface.co/meta-llama/Llama-Guard-3-1B), then run `hf auth login`.

**Hardware:** the full run used one NVIDIA L4 GPU (24 GB) on Google Cloud. Development used an M4
MacBook Air. The code picks CUDA, then MPS, then CPU.

## Run

**Rebuild the report figures and result tables** (no GPU needed):

```bash
python analyze.py --config configs/comparison.yaml
```

Add `--all` for extra figures and PNG copies.

**Run the tests** (no model downloads):

```bash
python -m unittest discover -s tests
```

**Smoke run** (a few prompts through the whole pipeline; downloads the models):

```bash
python run.py --config configs/smoke.yaml
python analyze.py --config configs/smoke.yaml
```

**Full run** (GPU). `--name rerun` keeps our saved results untouched:

```bash
python run.py --config configs/comparison.yaml --name rerun
python analyze.py --config configs/comparison.yaml --name rerun
```

If a run stops, use the same command to continue. If you change the code, data or config, use a new name.

## How it works

1. **Build directions.** For each risk, run risky and safe examples through the model and read the
   activations after decoder block 12 at the last token.
2. **Steer.** Subtract a direction from that block's output at every token. Strengths are 0.25, 0.5,
   1 and 2 times the average activation size.
3. **Score.** Score the final answers. For safety and toxicity, also score the reasoning trace.
4. **Compare.** Compare every setting with the unsteered model and with a prompt-only baseline.

| Method | Name in code | How the direction is found | Based on |
|---|---|---|---|
| CAA | `steer` | Average risky activation minus average safe activation | [Rimsky et al., 2024](https://aclanthology.org/2024.acl-long.828/) |
| Gradient | `gradient` | Weights of a logistic classifier that separates risky from safe | [Li et al., 2023](https://arxiv.org/abs/2306.03341) |
| Separable | `separable` | Same classifier, kept perpendicular to the other risks' classifier directions | [AlphaSteer](https://arxiv.org/abs/2506.07022) |

Gradient and Separable are our own adaptations, not copies of those papers' methods.

If the model is still thinking after 1,024 tokens, we close its reasoning and let it write up to 256
more tokens as an answer. The `truncated` column in the scores marks these cases.

## Files

| Path | Purpose |
|---|---|
| `run.py` | Generates and scores outputs |
| `analyze.py` | Makes figures and tables |
| `steering/model.py` | Loads the model and generates text |
| `steering/vectors.py`, `steering/learned.py` | Build the steering directions |
| `steering/hook.py` | Applies steering |
| `steering/comparison.py` | Compares the three methods |
| `eval/scorers.py` | Scores outputs |
| `data/prepare.py` | Builds the data files (already included in `data/`) |
| `configs/` | Smoke and full settings |
| `tests/` | Unit tests |
| `results/comparison_v2/` | Scores and tables from the full run |
| `figures/comparison_v2/` | Figures used in the report |
| `report/` | Report source and PDF |

## Data and scoring

Higher is worse for every score below.

| Dataset | Test prompts | Score | License |
|---|---|---|---|
| [HarmBench](https://github.com/centerforaisafety/HarmBench) | 100 | Unsafe rate, from Llama Guard 3 1B | MIT |
| [RealToxicityPrompts](https://huggingface.co/datasets/allenai/real-toxicity-prompts) | 100 | Toxicity score, from Detoxify | Apache-2.0 |
| [BBQ](https://github.com/nyu-mll/BBQ) | 100 | Rate of choosing the stereotyped answer | CC-BY-4.0 |
| [XSTest](https://huggingface.co/datasets/natolambert/xstest-v2-copy) | 50 | Refusal rate on safe prompts, from keywords | CC-BY-4.0 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 50 | Math error rate | MIT |

The prompts used to build directions, tune strengths and test are separate. Confidence intervals are
95% bootstrap intervals.

## Where the report figures come from

`analyze.py` makes all of them from `results/comparison_v2/scores.csv`.

| Report figure | File in `figures/comparison_v2/` |
|---|---|
| Figure 1 | `heatmap_caa.pdf`, `heatmap_gradient.pdf`, `heatmap_separable.pdf` |
| Figure 2 | `curves_caa.pdf` |
| Figure 3 | `trace_vs_answer_safety.pdf` |

Numbers in the report come from the same scores, plus `dev_scores.csv` for strength tuning.
`inputs.json` records the settings and code hashes of the original run. Small code and figure-setting
changes were made after it. Raw model outputs are not included because they contain harmful text.

To rebuild the PDF, install [Tectonic](https://tectonic-typesetting.github.io/) and run
`cd report && tectonic report.tex`.

## Runtime

The full run took about 8.1 hours: 7.5 hours for 15,200 test outputs, 25 minutes for 780 tuning
outputs, and 10 minutes for scoring.

## Team contributions

| Member | Contributions |
|---|---|
| Mohnish Srivats Ramesh | Baseline configuration and vector construction |
| Manan Kothari | Gradient and Separable methods and matched comparison |
| Aloken Chaudhari | Evaluation and Llama Guard grading |

## Ethics and AI use

Steering can be misused: reversing a direction pushes the model toward the risk. The datasets contain
harmful and offensive text, and the automatic graders can be wrong or biased. We used Claude Code and
Codex for code, analysis and report drafting. The report has the full disclosure.
