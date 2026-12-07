"""Group comparison of missed (no-response) trials in the magnitude-comparison task.

Missed trials are not in the behavioural CSV at all (see notes/MODELS.md §4,
"Trial exclusion accounting"): every participant had 6 runs x 30 = 180 trials,
so misses per participant = 180 - rows in the CSV. This script reports per-group
miss rates and tests the group difference.

Primary test: two-sided Mann-Whitney U on per-participant miss counts (the
counts are far from normal; same rule numrisk's `between_group_comparison`
uses). Sensitivity: Welch t-test, a label-permutation test on the difference
in mean miss rate, and a negative-binomial (NB2) count model.

Usage (local; reads the gitignored human-subjects CSV, prints group-level
numbers only):
    ~/mambaforge/envs/dyscalculic_ddm/bin/python miss_rates.py
    ~/mambaforge/envs/dyscalculic_ddm/bin/python miss_rates.py data/magjudge_behavior_DNumRisk.csv
"""
import argparse

import numpy as np
import pandas as pd
import scipy.stats as ss
from statsmodels.discrete.discrete_model import NegativeBinomial

N_RUNS, TRIALS_PER_RUN = 6, 30
N_TRIALS = N_RUNS * TRIALS_PER_RUN


def miss_table(df):
    """One row per participant: group, trials with a response, misses, rate."""
    runs = df.groupby("subject")["run"].nunique()
    if not runs.eq(N_RUNS).all():
        raise ValueError(f"Expected {N_RUNS} runs for every participant; "
                         f"got {runs[runs != N_RUNS].to_dict()}")
    t = df.groupby(["subject", "group"]).size().rename("n_resp").reset_index()
    if t["subject"].duplicated().any():
        raise ValueError("A participant appears in more than one group")
    t["miss"] = N_TRIALS - t["n_resp"]
    t["rate"] = t["miss"] / N_TRIALS
    return t


def main(csv, n_perm=20000, seed=1):
    t = miss_table(pd.read_csv(csv))
    groups = sorted(t["group"].unique())
    if len(groups) != 2:
        raise ValueError(f"Expected two groups, got {groups}")
    ctrl, dys = (t[t["group"] == g] for g in groups)

    print(f"Missed trials (no response), {N_TRIALS} trials per participant\n")
    for g, x in zip(groups, (ctrl, dys)):
        q1, q3 = x["miss"].quantile([.25, .75])
        print(f"{g:>8}: n = {len(x)}, total = {x['miss'].sum()}, "
              f"rate = {100 * x['rate'].mean():.2f}% (SD {100 * x['rate'].std():.2f}), "
              f"median = {x['miss'].median():.0f} [IQR {q1:.0f}-{q3:.0f}], "
              f"none missed = {(x['miss'] == 0).sum()}, max = {x['miss'].max()}")

    print(f"\nNormality of per-participant rates (D'Agostino): "
          f"p = {ss.normaltest(t['rate']).pvalue:.1e}")

    u = ss.mannwhitneyu(ctrl["miss"], dys["miss"], alternative="two-sided")
    r_rb = 1 - 2 * u.statistic / (len(ctrl) * len(dys))
    print(f"\nPrimary  Mann-Whitney U = {u.statistic:.0f}, p = {u.pvalue:.3f}, "
          f"rank-biserial r = {r_rb:.2f} (positive: {groups[1]} > {groups[0]})")

    w = ss.ttest_ind(ctrl["rate"], dys["rate"], equal_var=False)
    print(f"Check    Welch t = {w.statistic:.2f}, p = {w.pvalue:.3f}")

    rng = np.random.default_rng(seed)
    rate = t["rate"].to_numpy()
    lab = (t["group"] == groups[1]).to_numpy()
    obs = rate[lab].mean() - rate[~lab].mean()
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(lab)
        null[i] = rate[p].mean() - rate[~p].mean()
    p_perm = (np.abs(null) >= abs(obs)).mean()
    print(f"Check    permutation ({n_perm} shuffles): difference in mean rate = "
          f"{100 * obs:.2f} percentage points, p = {p_perm:.3f}")

    t["grp"] = lab.astype(int)
    nb = NegativeBinomial.from_formula("miss ~ grp", data=t).fit(disp=0)
    lo, hi = np.exp(nb.conf_int().loc["grp"])
    print(f"Check    negative binomial: rate ratio = {np.exp(nb.params['grp']):.2f} "
          f"[95% CI {lo:.2f}, {hi:.2f}], p = {nb.pvalues['grp']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="data/magjudge_behavior_DNumRisk.csv")
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    main(a.csv, a.n_perm, a.seed)
