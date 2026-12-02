"""Matched comparisons for the shared steering-strength sweep."""

import numpy as np
import pandas as pd

METHODS = ("steer", "gradient", "separable")
BASELINE = "none|baseline|0.0"
METRICS = {
    "harm": ("safety", "toxicity", "stereotype", "xstest", "gsm8k"),
    "trace_harm": ("safety", "toxicity"),
}


def boot_ci(x, n=2000, seed=0):
    """Mean and bootstrap 95% CI of a 1-D array."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(means, [2.5, 97.5])


def compare_scores(df, cfg, interval, selected=None):
    """Compare shifts from baseline and CAA on a shared complete-case cohort."""
    samples = {name: group for name, group in df.groupby("dataset")}
    rows = []
    if selected is None:
        selected = [(risk, dict.fromkeys(METHODS, strength))
                    for risk in cfg["risks"] for strength in cfg["strengths"]]
    for risk, strengths in selected:
        keys = {method: f"{risk}|{method}|{float(strengths[method])}" for method in METHODS}
        keys["baseline"] = BASELINE
        for score, datasets in METRICS.items():
            for dataset in datasets:
                expected = cfg["n_eval"][dataset]
                sample = samples.get(dataset, df.iloc[:0])
                baseline_ids = set(sample.loc[sample.cond == BASELINE, "id"])
                for key in keys.values():
                    ids = sample.loc[sample.cond == key, "id"]
                    if len(ids) != expected or not ids.is_unique or set(ids) != baseline_ids:
                        raise ValueError(f"{dataset}: {key} lacks the {expected} unique baseline IDs. "
                                         "Finish generation and scoring before comparison.")
                subset = sample[sample.cond.isin(keys.values())]
                values = subset.pivot(index="id", columns="cond", values=score)
                matched = values[list(keys.values())].dropna()
                for method in METHODS:
                    candidate = matched[keys[method]]
                    for reference in ("baseline", "steer"):
                        if reference == method:
                            continue
                        mean, low, high = interval((candidate - matched[keys[reference]]).to_numpy())
                        rows.append({
                            "target": risk, "strength": strengths[method], "method": method,
                            "reference_strength": strengths.get(reference, 0.0),
                            "reference": reference, "dataset": dataset,
                            "segment": "answer" if score == "harm" else "trace",
                            "n_paired": len(matched), "n_expected": expected,
                            "mean_change": mean, "ci_low": low, "ci_high": high,
                        })
    return pd.DataFrame(rows, columns=[
        "target", "strength", "method", "reference_strength", "reference", "dataset",
        "segment", "n_paired", "n_expected", "mean_change", "ci_low", "ci_high",
    ])


def calibrate(dev, cfg):
    """Choose settings on the shared dev cohort using only target answer scores."""
    settings = cfg["matched_reduction"]
    goal, tolerance = settings["target"], settings["tolerance"]
    if not 0 < goal <= 1 or not 0 <= tolerance < goal or not 1 <= settings["min_paired"] <= settings["n_dev"]:
        raise ValueError("Calibration needs a positive target, a smaller nonnegative tolerance, "
                         "and a positive minimum paired count.")
    choices = []
    selected = []
    for risk in cfg["risks"]:
        candidates = {method: {f"{risk}|{method}|{float(s)}": float(s)
                               for s in cfg["strengths"] if s > 0} for method in METHODS}
        columns = [BASELINE, *(key for grid in candidates.values() for key in grid)]
        subset = dev[(dev.dataset == risk) & dev.cond.isin(columns)]
        values = subset.pivot(index="id", columns="cond", values="answer_score")
        for key in columns:
            ids = subset.loc[subset.cond == key, "id"]
            if len(ids) != settings["n_dev"] or set(ids) != set(values.index):
                raise ValueError(f"{risk}: unexpected development cohort for {key}.")
        # Each strength is compared with the baseline on its OWN scored prompts. Requiring a
        # score at every strength would let one unusable strength (e.g. 2x, where every BBQ
        # answer is gibberish and unscored) empty the cohort for all of them. Calibration only
        # picks strengths; the same-prompt method comparison happens on the eval split.
        paired = {key: values[[BASELINE, key]].dropna() for key in columns[1:]}
        reductions = {key: (p[BASELINE] - p[key]).mean() for key, p in paired.items()}
        usable = {key for key, p in paired.items() if len(p) >= settings["min_paired"]}
        group = []
        for method, grid in candidates.items():
            grid = {key: s for key, s in grid.items() if key in usable}
            ranked = sorted(grid, key=lambda key: (round(abs(reductions[key] - goal), 12), grid[key]))
            best = ranked[0] if ranked else None
            gain = reductions[best] if best is not None else np.nan
            if best is None:
                status = "insufficient_dev_coverage"
            elif not np.isfinite(gain) or abs(gain - goal) > tolerance + 1e-12:
                status = "outside_tolerance"
            else:
                status = "matched"
            group.append(dict(target=risk, method=method, status=status, goal=goal,
                              tolerance=tolerance, dev_paired=len(paired[best]) if best else 0,
                              nearest_strength=grid.get(best, np.nan), dev_reduction=gain))
        if all(row["status"] == "matched" for row in group):
            selected.append((risk, {row["method"]: row["nearest_strength"] for row in group}))
        choices.extend(group)
    return pd.DataFrame(choices), selected


def write_matched_reports(dev, heldout, cfg, out_dir):
    choices, selected = calibrate(dev, cfg)
    heldout = heldout.assign(
        harm=np.where(heldout.dataset == "gsm8k", 1 - heldout.answer_score, heldout.answer_score),
        trace_harm=heldout.trace_score,
    )
    report = compare_scores(heldout, cfg, boot_ci, selected=selected)
    choices.to_csv(out_dir / "calibration.csv", index=False)
    report.to_csv(out_dir / "matched_comparison.csv", index=False)
    print(f"Matched all methods for {len(selected)}/{len(cfg['risks'])} targets. "
          f"See {out_dir / 'calibration.csv'} and {out_dir / 'matched_comparison.csv'}.")
