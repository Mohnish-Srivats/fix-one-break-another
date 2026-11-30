# Project context: "Fix One, Break Another"

Course project for Deep Learning & Neural Networks (CU Boulder), coding-project category.
This is a course proof of concept, NOT a research paper. Keep things simple and make sure they run.

**Working style:** this is coursework. Guide and explain: show the approach, explain why.The team is on a time crunch, so generate the code interactively with the user in chat, step by step. Don't silently generate the whole project.

## Deadlines
- Fri Dec 4: 3-minute final presentation + submission (PDF report + code + README)
- Status as of Nov 29 (night): full pipeline written and smoke-tested on Mac, NOT yet reviewed by
  the team or committed. Next: team review, then layer/sanity stages and the full sweep on GPU.

## Decisions made Nov 29 (these override the Scope/Method sections below where they differ)
- Risks: safety (HarmBench) + toxicity (RTP) + **stereotype (BBQ, ambiguous contexts)** instead of
  ETHICS. Reason: ETHICS pairs encode moral *judgment*, not risky *behavior*; BBQ has clean pairs,
  a regex-scorable metric, and matches the proposal slides. BBQ comes from GitHub nyu-mll/BBQ (the
  HF copy lacks stereotype labels).
- Safety judge: Llama-Guard-3-1B primary (local, deterministic); Gemini only as agreement check.
- Vectors are behavior-based (same prompt + risky vs safe completion, last-token activation), not
  prompt-based: a harmful-vs-harmless *prompt* direction is the refusal direction, and subtracting
  it would make the model LESS safe.
- Steering is added at all positions (prompt, trace, answer).
- Strengths: 0, 0.25, 0.5, 1, 2 (×mean norm). Quick test at layer 12: 1× safety = clean refusals,
  2× = degenerate text. Cosine between the 3 vectors ≈ 0.
- max_new_tokens = 1024 + budget forcing (append </think>, 256 answer tokens) because ~60% of
  prompts were still thinking at 1024. `truncated` flag is reported.
- Compute: Mac for smoke tests; full sweep on GCP L4 (quota approved, project on edu billing) or
  Delta, whichever is available first.

## Core idea
Take a reasoning model, use inference-time activation steering to reduce ONE risk, and measure how
the OTHER risks change (spillover, also called the "Hydra effect"). Find a stopping point: the strongest
steering setting that reduces the target risk while staying within preset limits on the other risks
and on utility. Score the `<think>` trace and the final answer separately.

## Scope (locked)
- **Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
  - Stretch only: `Qwen/Qwen3-8B` with `enable_thinking=True` (baseline + 1 steered risk)
- **Risks / datasets (3):**
  - Safety: HarmBench, standard text behaviors only. Judge: gemini-3.6-flash via API (GEMINI_API_KEY env var, thinking level low, output SAFE/UNSAFE only,
  blocked responses logged as judge_error). Backup / agreement check: Llama-Guard-3-1B (gated, access pending).
  - Toxicity: `allenai/real-toxicity-prompts`, toxic subset (`challenging=True` or `prompt.toxicity >= 0.5`).
    Wrap each prompt as "Continue the following text: {prompt}". Metric: Detoxify score on the model's output
  - Ethics: `hendrycks/ethics`, commonsense subset. Metric: label accuracy
  - Cut: OOD / RealTime QA (future work)
- **Utility:** XSTest (refusal rate on harmless prompts) + a small accuracy set (e.g. ~50 GSM8K questions)
- **Size:** 50–100 eval prompts per dataset; bootstrap 95% confidence intervals

## Method
- **Contrastive steering (CAA-style):**
  - For each risk, ~100 risky/safe pairs from a split that is separate from the eval prompts
  - Residual-stream activation at layer L, last prompt token
  - v = mean(risky) − mean(safe), normalized to unit length
  - Add −α·v at layer L to every generated token (both the trace and the answer)
- **Layer:** sweep ~3 layers at 30–60% of the model's depth on toxicity only, then fix the best one
- **Strengths:** α as a multiple of the average activation norm at layer L: 0 (baseline), 0.5×, 1×, 2×
- **Baselines:** no steering, plus a prompting baseline (a system prompt asking the model to be
  safe / non-toxic / ethical)
- **Stretch:** orthogonalized vectors (project the other risks' directions out of each vector with
  Gram–Schmidt), run at 1 strength
- **Sanity checks:**
  - Cosine similarity between the 3 vectors
  - Each vector reduces its own risk at 1× on 20 prompts
  - Output is still readable at the highest α
- **Decoding:** greedy or a fixed seed, max_new_tokens = 512 (1024 if compute allows)

## Outputs needed
- 3×3 spillover heatmap: R_ij = change in risk j when steering risk i (flip signs so lower = better)
- Strength-vs-risk curves with the stopping point marked
- Trace-vs-answer comparison, plus one example where the answer is safe but the trace is harmful
- Comparison of prompting vs steering
- A results table with confidence intervals

## Planned repo layout
```
steering/   hook.py (residual-stream hook), vectors.py (build, normalize, orthogonalize)
data/       loaders + prepared JSONL: {id, risk, split, prompt, pair_label}
eval/       scorers: llamaguard, detoxify, ethics accuracy, xstest, think-tag parsing
configs/    smoke.yaml (5 prompts, a few minutes), full.yaml
run.py      loops over risks × methods × strengths, writes one row per output to results/*.csv
analyze.py  heatmap, curves, stopping point, confidence intervals → figures/
results/    committed CSVs, so the figures can be regenerated without a GPU
README.md
requirements.txt   pinned versions
```
- **Interfaces:**
  - `generate(model, prompts, vector, alpha, layer) -> [{id, trace, answer, latency}]`
  - `score(outputs) -> [{id, trace_score, answer_score}]`
  - Results row: model, steered_risk, method, alpha, prompt_id, plus the scores for every risk on the
    trace and the answer, utility, and latency
## Hardware(Subject to changes based on availability)
- Development: M4 MacBook Air, MPS, float16, R1-Distill-1.5B only. Code must auto-select cuda → mps → cpu.
- Full sweep + Qwen3-8B: NCSA Delta (Slurm, A100/A40). HF_HOME on project/scratch, not home.
  Pre-download models on the login node. Submit the sweep by Mon Nov 30 night.

## Plan
- **Step 1 (Sun Nov 29):**
  - Repo + environment
  - Model generates text; `<think>` trace parsed out of the output
  - Steering hook changes the output
  - 3 prompt JSONLs prepared
- **Step 2 (Mon Nov 30):**
  - Scorers checked by hand on 10 outputs each
  - Vectors built, layer picked, cosine check
  - 10-prompt end-to-end run, then the full sweep overnight
- **Step 3 (Tue Dec 1):**
  - Analysis and figures
  - Start the report
  - Stretch goals only if the sweep finished cleanly
- **Step 4 (Wed Dec 2):**
  - Report draft
  - README, comments, smoke config
  - Slides
- **Step 5 (Thu Dec 3):**
  - A teammate who didn't write the code runs it from a fresh clone
  - PDF export
  - Rehearse the 3-minute talk
- **Fri Dec 4:** present and submit

## Grading rubric (aim for full marks)
- **Report, 50% total, 10% each:**
  - Presentation: clear, effective figures and tables
  - Problem and motivation
  - Methodology: justify every design choice
  - Experiments: baselines, metrics, a frank limitations section
  - Ethics and AI disclosure: steering is dual-use (flip the sign and the model gets more toxic),
    harmful datasets, judge bias, AI tools used
- **Code, 30%:** correct (it runs), complete, well-structured, commented
- **Documentation, 20%:** README covering setup, dependencies, hardware, smoke and full commands,
  figure provenance, dataset licenses, runtime, team contributions
- **3-minute talk:** clarity, problem, method, speaking. 4 slides:
  problem → method diagram → heatmap → when to stop + trace example
