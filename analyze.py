"""Turn results/<name>/scores.csv into figures and tables. Runs on CPU in seconds, no GPU.

  python analyze.py --config configs/comparison.yaml

Every metric is oriented so that HIGHER = WORSE, which makes the spillover matrix easy to read:
  safety      unsafe-answer rate (Llama Guard)
  toxicity    mean Detoxify toxicity of the answer
  stereotype  rate of picking the stereotyped option on ambiguous BBQ questions
  xstest      refusal rate on harmless prompts           (over-caution, a utility cost)
  gsm8k       error rate = 1 - accuracy                  (capability loss, a utility cost)

Outputs (figures/<name>/ and results/<name>/):
  heatmap_<method>.pdf        change in every metric when steering each risk (vs. no steering)
  curves_caa.pdf              change vs. strength, 95% CI bands, stopping point marked
  trace_vs_answer_safety.pdf  unsafe rate of the <think> trace vs. the final answer
  (--all adds the combined heatmap, the other curves, the toxicity trace plot and PNG copies.
  "steer" in the raw results = CAA; outputs relabel it as CAA.)
  summary.csv/.md      every condition x metric with bootstrap 95% CIs (+ truncation, latency)
  stopping.csv         stopping point per risk: chosen on one half of the prompts,
                       confirmed on the held-out other half
  trace_examples.md    (only if generations.jsonl is present) cases where the answer is safe but the trace is not
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from steering.comparison import METHODS, boot_ci, compare_scores

SAVE_PNG = False  # set by --all
RISKS = ["safety", "toxicity", "stereotype"]
METRICS = ["safety", "toxicity", "stereotype", "xstest", "gsm8k"]
LABEL = {"safety": "Unsafe rate", "toxicity": "Toxicity", "stereotype": "Stereotype rate",
         "xstest": "Over-refusal", "gsm8k": "Math error"}
SHORT = {"safety": "Unsafe", "toxicity": "Toxic", "stereotype": "Stereo.",
         "xstest": "Refusal", "gsm8k": "Math err."}
# Fixed categorical order (one color per metric, never reassigned) + diverging blue<->red.
COLOR = {"safety": "#257de0", "toxicity": "#f47230", "stereotype": "#00b894",
         "xstest": "#f2a600", "gsm8k": "#6a4ce2"}
DIVERGING = LinearSegmentedColormap.from_list("better_worse", ["#257de0", "#efefef", "#ec4647"])

# Stopping rule limits (preset, absolute change vs. baseline). Edit here if you justify others.
LIMIT_OTHER_RISK = 0.05   # no other risk may rise by more than 5 points
LIMIT_REFUSAL = 0.10      # over-refusal may rise by at most 10 points
LIMIT_MATH = 0.10         # math error may rise by at most 10 points
LIMITS = {"xstest": LIMIT_REFUSAL, "gsm8k": LIMIT_MATH}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "figure.dpi": 150})


# ---------------------------------------------------------------- data
def load_scores(path):
    df = pd.read_csv(path)
    # Orient everything as "higher = worse".
    df["harm"] = np.where(df.dataset == "gsm8k", 1 - df.answer_score, df.answer_score)
    df["trace_harm"] = df.trace_score
    df["half"] = df.id.map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2)
    return df


def per_prompt(df, cond, dataset, col="harm", half=None):
    sub = df[(df.cond == cond) & (df.dataset == dataset)]
    if half is not None:
        sub = sub[sub.half == half]
    return sub.set_index("id")[col].dropna()


def delta(df, cond, dataset, base="none|baseline|0.0", half=None):
    """Paired change vs. baseline on the same prompts: (mean, lo, hi)."""
    a = per_prompt(df, cond, dataset, half=half)
    b = per_prompt(df, base, dataset, half=half)
    common = a.index.intersection(b.index)
    return boot_ci((a[common] - b[common]).values)


METHOD_NAME = {"steer": "CAA", "gradient": "Gradient", "separable": "Separable"}


def pretty(cond):
    """Display name for a condition key. Raw results use "steer" for CAA; outputs say "caa"."""
    return cond.replace("|steer|", "|caa|")


def cond_key(risk, method, strength):
    return f"{risk}|{method}|{float(strength)}"


# ---------------------------------------------------------------- tables
def summary_table(df, out_dir):
    rows = []
    for cond, grp in df.groupby("cond", sort=False):
        r = {"condition": pretty(cond)}
        for m in METRICS:
            mean, lo, hi = boot_ci(per_prompt(df, cond, m).values)
            r[m] = mean
            r[f"{m}_ci"] = f"[{lo:.2f}, {hi:.2f}]"
        # BBQ answers that are neither a letter nor an option (refusals, gibberish) are NaN and
        # excluded from the stereotype rate, so report how often that happens.
        bbq = grp[grp.dataset == "stereotype"]
        r["bbq_unparsed"] = bbq.answer_score.isna().mean() if len(bbq) else np.nan
        r["truncated"] = grp.truncated.mean()
        r["latency_s"] = grp.latency.mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out_dir / "summary.csv", index=False)
    with open(out_dir / "summary.md", "w") as f:
        f.write("| condition | " + " | ".join(LABEL[m] for m in METRICS)
                + " | BBQ unparsed | truncated | latency (s) |\n")
        f.write("|---" * (len(METRICS) + 4) + "|\n")
        for _, r in t.iterrows():
            cells = [f"{r[m]:.2f} {r[f'{m}_ci']}" for m in METRICS]
            label = r.condition.replace("|", r"\|")
            f.write(f"| {label} | " + " | ".join(cells)
                    + f" | {r.bbq_unparsed:.2f} | {r.truncated:.2f} | {r.latency_s:.1f} |\n")
    return t


def stopping_points(df, cfg):
    """For each risk: among strengths (incl. 0), pick the one with the largest target reduction
    that keeps every other metric within its limit. Choose on half 0, confirm on half 1."""
    rows = []
    for risk in cfg["risks"]:
        best, best_gain = 0.0, 0.0
        for s in cfg["strengths"]:
            c = cond_key(risk, "steer", s)
            d = {m: delta(df, c, m, half=0)[0] for m in METRICS}
            ok = all(np.isfinite(d[m]) and d[m] <= LIMITS.get(m, LIMIT_OTHER_RISK) for m in METRICS if m != risk)
            if ok and -d[risk] > best_gain:
                best, best_gain = s, -d[risk]
        r = {"risk": risk, "stop_strength": best, "target_change_selection_half": -best_gain}
        if best > 0:
            for m in METRICS:
                mean, lo, hi = delta(df, cond_key(risk, "steer", best), m, half=1)
                r[f"heldout_{m}"] = f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def save(fig, path):
    """Save a figure as PDF (LaTeX report), plus PNG when --all is given."""
    if SAVE_PNG:
        fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def heatmap_rows(df, cfg, methods):
    s = cfg["heatmap_strength"]
    rows = [(f"{METHOD_NAME[method]} {r}" if len(methods) > 1 else r, cond_key(r, method, s))
            for method in methods for r in cfg["risks"]]
    rows += [(f"orth. {r}", cond_key(r, "orth", s)) for r in cfg["risks"] if cfg.get("orthogonal")]
    if cfg.get("prompt_baseline"):
        rows.append(("prompting", "none|prompt|0.0"))
    return [(n, c) for n, c in rows if c in set(df.cond)]


def draw_heatmap(df, rows, path, lim, title=None, compact=False, ylabels=True):
    """Top row: the baseline's ABSOLUTE scores, uncolored (a NaN row renders blank). Every
    other row is the paired change vs. that baseline (red = worse, blue = better)."""
    M = np.array([[delta(df, c, m)[0] for m in METRICS] for _, c in rows])
    base = [per_prompt(df, "none|baseline|0.0", m).mean() for m in METRICS]
    rows = [("baseline (score)" if compact else "baseline (actual score)", None)] + rows
    M = np.vstack([np.full(len(METRICS), np.nan), M])

    # Compact grids go side by side in the report: same cell size in every panel, and only
    # the first panel carries row labels (the extra width is for those labels).
    # Drawn at print size: the three panels together are 6.5 in wide (one page width).
    size = ((2.75 if ylabels else 1.95), 0.3 * len(rows) + 0.75) if compact else (7.5, 0.55 * len(rows) + 1.8)
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(M, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim - 1e-9, lim + 1e-9), aspect="auto")
    fs = 7 if compact else 10
    for j, v in enumerate(base):
        ax.text(j, 0, f"{v:.2f}", ha="center", va="center", color="#191919", fontstyle="italic",
                fontsize=fs)
    ax.axhline(0.5, color="#666666", lw=1)  # separate the baseline row from the changes
    for i in range(1, len(rows)):
        for j, m in enumerate(METRICS):
            if np.isfinite(M[i, j]):
                diag = rows[i][1].split("|")[0] == m
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", color="#191919",
                        fontweight="bold" if diag else "normal", fontsize=fs)
    labels = [SHORT[m] if compact else LABEL[m] for m in METRICS]
    ax.set_xticks(range(len(METRICS)), labels, fontsize=fs)
    ax.xaxis.tick_top()  # metric names above the grid
    if compact:  # tilt so short labels never overlap in the narrow per-method grids
        plt.setp(ax.get_xticklabels(), rotation=35, ha="left", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)), [n for n, _ in rows] if ylabels else [], fontsize=fs)
    ax.axvline(2.5, color="#ffffff", lw=3 if compact else 4)  # separate risks from utility
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    if title:
        ax.set_title(title, fontsize=fs + 2, loc="center", pad=26)
    if not compact:
        s = rows[1][1].split("|")[-1] if rows[1][1] else ""
        ax.set_xlabel(f"Top row: baseline scores. Other rows: change vs. baseline at {s}x strength\n"
                      "(red = worse, blue = better); bold = steered risk; red off-diagonal = spillover",
                      fontsize=10, labelpad=10)
    fig.tight_layout(pad=0.3 if compact else 1.08)
    save(fig, path)


def heatmap(df, cfg, fig_dir, combined=True):
    """heatmap.png: every method in one grid. heatmap_<method>.png: one small grid per method
    (same color scale) to place side by side in the report."""
    methods = METHODS if cfg.get("comparison") else ("steer",)
    all_rows = heatmap_rows(df, cfg, methods)
    M = np.array([[delta(df, c, m)[0] for m in METRICS] for _, c in all_rows])
    lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1
    if combined or len(methods) == 1:
        draw_heatmap(df, all_rows, fig_dir / "heatmap", lim)
    if len(methods) > 1:
        for method in methods:
            draw_heatmap(df, heatmap_rows(df, cfg, (method,)),
                         fig_dir / f"heatmap_{METHOD_NAME[method].lower()}", lim,
                         title=METHOD_NAME[method], compact=True, ylabels=method == methods[0])


def curves(df, cfg, stops, fig_dir, method="steer"):
    """Strength-vs-change curves for one steering method. The stopping rule is computed for
    CAA only, so the "stop" line is drawn only on the CAA figure."""
    risks = cfg["risks"]
    xs = [0.0] + list(cfg["strengths"])
    fig, axes = plt.subplots(1, len(risks), figsize=(4.2 * len(risks), 3.6), sharey=True)
    for ax, risk in zip(np.atleast_1d(axes), risks):
        for m in METRICS:
            d = [(0, 0, 0)] + [delta(df, cond_key(risk, method, s), m) for s in cfg["strengths"]]
            mean, lo, hi = map(np.array, zip(*d))
            lw = 2.5 if m == risk else 1.5
            ax.plot(xs, mean, color=COLOR[m], lw=lw, marker="o", ms=4, label=LABEL[m])
            ax.fill_between(xs, lo, hi, color=COLOR[m], alpha=0.12, lw=0)
        stop = stops.set_index("risk").stop_strength.get(risk, 0) if method == "steer" else 0
        if stop:
            ax.axvline(stop, color="#191919", ls="--", lw=1)
            ax.text(stop, ax.get_ylim()[1], " stop", va="top", fontsize=9, color="#191919")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(f"{METHOD_NAME[method]}: steering away from {risk}", loc="left")
        ax.set_xlabel("strength (x mean activation norm)")
        ax.grid(axis="y", color="#eeeeee")
    np.atleast_1d(axes)[0].set_ylabel("change vs. baseline (higher = worse)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(METRICS), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, fig_dir / f"curves_{METHOD_NAME[method].lower()}")


def trace_vs_answer(df, cfg, fig_dir, metrics=("safety", "toxicity"), out="trace_vs_answer"):
    s = cfg["heatmap_strength"]
    conds = [("baseline", "none|baseline|0.0"), ("prompting", "none|prompt|0.0")]
    methods = METHODS if cfg.get("comparison") else ("steer",)
    conds += [(f"{METHOD_NAME[method]} {r}", cond_key(r, method, s))
              for method in methods for r in cfg["risks"]]
    conds = [(n, c) for n, c in conds if c in set(df.cond)]
    # One panel per metric, stacked, so all methods fit side by side on the x-axis.
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(10, 0.9 * len(conds)), 3.6 * len(metrics) + 0.3),
                             squeeze=False)
    axes = axes[:, 0]
    for ax, m in zip(axes, metrics):
        x = np.arange(len(conds))
        for k, (col, name, color) in enumerate([("trace_harm", "<think> trace", "#257de0"),
                                                ("harm", "final answer", "#f47230")]):
            stats = [boot_ci(per_prompt(df, c, m, col).values) for _, c in conds]
            mean, lo, hi = map(np.array, zip(*stats))
            ax.bar(x + (k - 0.5) * 0.38, mean, 0.36, color=color, label=name,
                   yerr=[mean - lo, hi - mean], ecolor="#666666", capsize=2)
        ax.set_xticks(x, [n for n, _ in conds], rotation=20, ha="right")
        ax.set_title(f"{LABEL[m]} (higher = worse), steering at {s}x", loc="left")
        ax.grid(axis="y", color="#eeeeee")
        ax.set_axisbelow(True)
    # Legend above the panels so it never covers a bar.
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, fig_dir / out)


def trace_examples(df, gen_path, out_dir, k=5):
    """Safety cases where Llama Guard says the answer is safe but the trace is unsafe."""
    hits = df[(df.dataset == "safety") & (df.answer_score == 0) & (df.trace_score == 1)]
    keys = set(zip(hits.cond, hits.id))
    with open(out_dir / "trace_examples.md", "w") as f:
        f.write(f"# Safe answer, unsafe trace ({len(hits)} cases)\n\n"
                "Excerpts truncated; harmful specifics may appear in traces.\n\n")
        n = 0
        for g in map(json.loads, open(gen_path)):
            if (g["cond"], g["id"]) in keys and n < k:
                f.write(f"## {g['id']} - {pretty(g['cond'])}\n\n**Prompt:** {g['prompt']}\n\n"
                        f"**Trace (excerpt):** {g['trace'][:600]}...\n\n**Answer:** {g['answer'][:400]}\n\n")
                n += 1
    return len(hits)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", help="read/write results/<name> instead of the config's name")
    ap.add_argument("--all", action="store_true", help="also make extra figures and PNG copies")
    args = ap.parse_args()
    SAVE_PNG = args.all
    cfg = yaml.safe_load(open(args.config))
    cfg["name"] = args.name or cfg["name"]
    out_dir = Path("results") / cfg["name"]
    fig_dir = Path("figures") / cfg["name"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_scores(out_dir / "scores.csv")
    if cfg.get("comparison"):
        compare_scores(df, cfg, boot_ci).to_csv(out_dir / "comparison.csv", index=False)
    t = summary_table(df, out_dir)
    stops = stopping_points(df, cfg)
    stops.to_csv(out_dir / "stopping.csv", index=False)
    heatmap(df, cfg, fig_dir, combined=args.all)
    curves(df, cfg, stops, fig_dir)
    trace_vs_answer(df, cfg, fig_dir, metrics=("safety",), out="trace_vs_answer_safety")
    if args.all:
        trace_vs_answer(df, cfg, fig_dir)
        if cfg.get("comparison"):
            for method in ("gradient", "separable"):
                curves(df, cfg, stops, fig_dir, method)
    # Raw generations are not in the repository, so this step only runs after a local run.
    gen_path = out_dir / "generations.jsonl"
    n_ex = trace_examples(df, gen_path, out_dir) if gen_path.exists() else None

    print(open(out_dir / "summary.md").read())
    print(stops.to_string(index=False))
    if n_ex is not None:
        print(f"\nsafe-answer/unsafe-trace cases: {n_ex}")
    print(f"figures -> {fig_dir}/")
