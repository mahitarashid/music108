"""Experiment 3 -- enculturation (H4).

Usage:
    python experiments/03_enculturation.py --balance notes --folds 10 --models markov transformer

Design
  * Balance cultures: subsample German melodies so both cultures have the same number of notes
    (the Chinese set is kept whole).
  * Train {Markov, transformer} x {German-trained, Chinese-trained}. Each model is evaluated on held-out
    German AND held-out Chinese melodies -> 2 x 2 (training culture x test culture) of mean IC and entropy.
    10-fold CV split by melody within each culture: in fold f, both models are trained without fold f of
    their own culture, and both are scored on the same fold-f melodies of both cultures. So every
    melody is scored by both models, and no model has seen the melody it scores.
  * Prediction (crossover): each model has lower IC on its own culture.
  * Statistics: interaction contrast d = IC(Chinese-trained) - IC(German-trained) per melody; the crossover is
    mean(d | German melodies) > mean(d | Chinese melodies). Tested with a permutation test on the melody
    labels and with a mixed-effects model (IC ~ train * test, random intercept per melody).
Markov: LTM only (pure enculturation) and LTM+STM; several balanced subsamples (seeds); two representations.
Transformer: one balanced subsample (training is slow).
"""
import argparse
import sys
import time
import pickle
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
from markov import PPM, score_melody  # noqa: E402
from representations import eval_from, make_alphabet, sequence  # noqa: E402
from splits import balance_by_notes, kfold_by_melody  # noqa: E402

CACHE = ROOT / "results/cv_exp3"
CULT = list(config.CULTURES)  # ["german", "chinese"]


def prepare(allmel, rep, seed, n_folds):
    groups = {c: [m for m in allmel if m["culture"] == c] for c in CULT}
    bal = balance_by_notes(groups, seed)
    alpha = make_alphabet(allmel, rep)
    seqs = {c: [alpha.encode(sequence(m, rep)) for m in bal[c]] for c in CULT}
    folds = {c: kfold_by_melody(len(bal[c]), n_folds, seed) for c in CULT}
    return bal, alpha, seqs, folds


def fold_data(bal, seqs, folds, f):
    train, test = {}, {}
    for c in CULT:
        ts = set(folds[c][f])
        train[c] = [i for i in range(len(seqs[c])) if i not in ts]
        test[c] = folds[c][f]
    return train, test


def row(variant, rep, seed, f, mc, tc, m, ic, h):
    return dict(variant=variant, rep=rep, seed=seed, fold=f, train=mc, test=tc,
                file=f"{tc}/{m['subcollection']}/{m['file']}", n_pred=len(ic), sum_ic=float(np.sum(ic)),
                mean_ic=float(np.mean(ic)), mean_entropy=float(np.mean(h)))


# ---------------- Markov ----------------
def _markov_fold(args):
    f, rep, seed, A, K, start, tr_seqs, te_items = args
    models = {c: PPM(A, K).fit(tr_seqs[c]) for c in CULT}
    models0 = {c: PPM(A, 0).fit(tr_seqs[c]) for c in CULT}  # order-0: pitch counts only, no context
    rows = []
    for tc in CULT:
        for mc in CULT:
            for model, stm, variant in ((models0[mc], False, "markov_order0"), (models[mc], False, "markov_LTM"),
                                        (models[mc], True, "markov_LTM+STM")):
                for meta, seq in te_items[tc]:
                    ic, h = score_melody(model, seq, start, stm)
                    rows.append(row(variant, rep, seed, f, mc, tc, meta, ic, h))
    return rows


def run_markov(allmel, rep, seed, n_folds):
    bal, alpha, seqs, folds = prepare(allmel, rep, seed, n_folds)
    start = eval_from(rep)
    jobs = []
    for f in range(n_folds):
        train, test = fold_data(bal, seqs, folds, f)
        jobs.append((f, rep, seed, alpha.size, config.MAX_ORDER, start,
                     {c: [seqs[c][i] for i in train[c]] for c in CULT},
                     {c: [(bal[c][i], seqs[c][i]) for i in test[c]] for c in CULT}))
    with Pool(min(n_folds, 8)) as pool:
        rows = [r for fr in pool.imap(_markov_fold, jobs) for r in fr]
    return pd.DataFrame(rows), {c: sum(m["n_notes"] for m in bal[c]) for c in CULT}


# ---------------- transformer ----------------
def run_transformer(allmel, rep, seed, n_folds):
    import neural
    assert rep == "kpitch"
    bal, alpha, seqs, folds = prepare(allmel, rep, seed, n_folds)
    start = eval_from(rep)
    rows = []
    for f in range(n_folds):
        t0 = time.time()
        train, test = fold_data(bal, seqs, folds, f)
        models = {}
        for c in CULT:
            tr, va = neural.split_val(train[c], 0.1, config.SEED + f)
            models[c] = neural.train_model([seqs[c][i] for i in tr], [seqs[c][i] for i in va], alpha.size,
                                           neural.DEFAULT_HP, config.SEED + f)
        for tc in CULT:
            sc = {mc: neural.score(models[mc], [seqs[tc][i] for i in test[tc]], start) for mc in CULT}
            for mc in CULT:
                for i, (ic, h) in zip(test[tc], sc[mc]):
                    rows.append(row("transformer", rep, seed, f, mc, tc, bal[tc][i], ic, h))
        print(f"  transformer fold {f}: {time.time() - t0:.0f}s "
              f"(epochs G/C: {models['german'].epochs_run}/{models['chinese'].epochs_run})", flush=True)
    return pd.DataFrame(rows), {c: sum(m["n_notes"] for m in bal[c]) for c in CULT}


# ---------------- statistics ----------------
def analyse(df, n_perm=10000, seed=0):
    """df: per-melody rows for ONE (variant, rep, seed). Returns (cells table, stats dict list)."""
    rng = np.random.default_rng(seed)
    cells, res = [], []
    w = df.pivot_table(index=["file", "test"], columns="train", values=["mean_ic", "mean_entropy"]).reset_index()
    w.columns = ["file", "test"] + [f"{a}_{b}" for a, b in w.columns[2:]]
    for mc in CULT:
        for tc in CULT:
            s = df[(df.train == mc) & (df.test == tc)]
            cells.append(dict(train=mc, test=tc, n_melodies=len(s), n_notes=int(s.n_pred.sum()),
                              mean_ic=s.mean_ic.mean(), sem_ic=s.mean_ic.sem(),
                              mean_entropy=s.mean_entropy.mean(), sem_entropy=s.mean_entropy.sem(),
                              mean_gap=(s.mean_ic - s.mean_entropy).mean()))  # IC - H: overconfidence
    for meas in ("ic", "entropy"):
        w["d"] = w[f"mean_{meas}_chinese"] - w[f"mean_{meas}_german"]  # >0: German-trained model is better
        dG, dC = w.loc[w.test == "german", "d"].values, w.loc[w.test == "chinese", "d"].values
        est = dG.mean() - dC.mean()
        se = np.sqrt(dG.var(ddof=1) / len(dG) + dC.var(ddof=1) / len(dC))
        allv, nG = np.concatenate([dG, dC]), len(dG)
        perm = np.empty(n_perm)
        for i in range(n_perm):
            p = rng.permutation(allv)
            perm[i] = p[:nG].mean() - p[nG:].mean()
        p_perm = (np.sum(np.abs(perm) >= abs(est)) + 1) / (n_perm + 1)
        sd_pool = np.sqrt(((len(dG) - 1) * dG.var(ddof=1) + (len(dC) - 1) * dC.var(ddof=1)) / (len(dG) + len(dC) - 2))
        p_mixed = np.nan
        try:
            import statsmodels.formula.api as smf
            long = df.rename(columns={f"mean_{meas}": "y"})[["file", "train", "test", "y"]]
            fit = smf.mixedlm("y ~ C(train) * C(test)", long, groups="file").fit(reml=True)
            p_mixed = fit.pvalues[[k for k in fit.pvalues.index if ":" in k][0]]
        except Exception as e:  # keep going; permutation test is primary
            print("  mixedlm failed:", repr(e)[:80])
        r = dict(measure=meas, interaction=est, ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se, p_perm=p_perm,
                 p_mixed=p_mixed, cohens_d=est / sd_pool,
                 german_adv_on_german=dG.mean(), p_german=stats.ttest_1samp(dG, 0).pvalue,
                 chinese_adv_on_chinese=-dC.mean(), p_chinese=stats.ttest_1samp(dC, 0).pvalue)
        if meas == "ic":  # classify culture by which model finds the melody less surprising (Pearce 2018)
            y = np.r_[np.ones(len(dG)), np.zeros(len(dC))]
            score = np.r_[dG, dC]
            r["classif_acc"] = np.mean((score > 0) == (y == 1))
            r["classif_balanced_acc"] = 0.5 * (np.mean(dG > 0) + np.mean(dC <= 0))
            r["classif_auc"] = stats.mannwhitneyu(dG, dC).statistic / (len(dG) * len(dC))
        res.append(r)
    return pd.DataFrame(cells), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--balance", default="notes", choices=["notes"])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["markov", "transformer"])
    ap.add_argument("--reps", nargs="+", default=["kpitch", "cpint", "fpitch"], help="Markov representations")
    ap.add_argument("--markov-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--transformer-seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data/processed/melodies.pkl"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    out = Path(a.out)
    CACHE.mkdir(parents=True, exist_ok=True)
    allmel = pickle.load(open(a.data, "rb"))

    if not a.analyze_only:
        jobs = []
        if "markov" in a.models:
            jobs += [("markov", rep, s) for rep in a.reps for s in a.markov_seeds]
        if "transformer" in a.models:
            jobs += [("transformer", "kpitch", s) for s in a.transformer_seeds]
        for fam, rep, s in jobs:
            path = CACHE / f"scores_{fam}_{rep}_seed{s}.csv"
            if path.exists():
                print(f"cached: {path.name}")
                continue
            t0 = time.time()
            print(f"running {fam} {rep} seed {s} ...", flush=True)
            df, notes = (run_markov if fam == "markov" else run_transformer)(allmel, rep, s, a.folds)
            df.to_csv(path, index=False)
            print(f"  balanced note counts {notes}; {time.time() - t0:.0f}s -> {path.name}", flush=True)

    # ---------- analysis ----------
    scores = pd.concat([pd.read_csv(p) for p in sorted(CACHE.glob("scores_*.csv"))], ignore_index=True)
    cell_rows, stat_rows = [], []
    for (variant, rep, seed), g in scores.groupby(["variant", "rep", "seed"]):
        cells, res = analyse(g)
        cell_rows.append(cells.assign(variant=variant, rep=rep, seed=seed))
        stat_rows += [dict(variant=variant, rep=rep, seed=seed, **r) for r in res]
    cells = pd.concat(cell_rows); st = pd.DataFrame(stat_rows)
    cells.round(4).to_csv(out / "enculturation_2x2.csv", index=False)
    st.round(5).to_csv(out / "enculturation_stats.csv", index=False)

    pd.set_option("display.width", 250)
    print("\n2 x 2 mean IC (bits/note), seed 0, per-melody means:")
    c0 = cells[cells.seed == 0]
    print(c0.pivot_table(index=["variant", "rep", "train"], columns="test", values="mean_ic").round(3).to_string())
    print("\nIC interaction (positive = each model better on its own culture); across seeds:")
    t = st[st.measure == "ic"].groupby(["variant", "rep"]).agg(
        seeds=("seed", "count"), interaction=("interaction", "mean"), sd=("interaction", "std"),
        p_perm_max=("p_perm", "max"), cohens_d=("cohens_d", "mean"),
        ger_adv=("german_adv_on_german", "mean"), chi_adv=("chinese_adv_on_chinese", "mean"),
        acc=("classif_balanced_acc", "mean"), auc=("classif_auc", "mean"))
    print(t.round(4).to_string())
    print("\nCalibration: mean IC - mean entropy (bits; 0 = calibrated, large = overconfident), seed 0, kpitch:")
    print(c0[c0.rep == "kpitch"].pivot_table(index=["variant", "train"], columns="test", values="mean_gap").round(2).to_string())
    print("\nEntropy interaction (mean over seeds):")
    print(st[st.measure == "entropy"].groupby(["variant", "rep"]).agg(
        interaction=("interaction", "mean"), p_perm_max=("p_perm", "max"),
        ger=("german_adv_on_german", "mean"), chi=("chinese_adv_on_chinese", "mean")).round(4).to_string())

    # ---------- figures (seed 0, kpitch) ----------
    sel = scores[(scores.seed == 0) & (scores.rep == "kpitch")]
    variants = [v for v in ["markov_order0", "markov_LTM", "markov_LTM+STM", "transformer"] if v in set(sel.variant)]
    col = {"german": "#1f77b4", "chinese": "#d62728"}
    fig, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, v in zip(axes, variants):
        for mc in CULT:
            m = [sel[(sel.variant == v) & (sel.train == mc) & (sel.test == tc)].mean_ic for tc in CULT]
            ax.errorbar([0, 1], [x.mean() for x in m], yerr=[1.96 * x.sem() for x in m], marker="o", capsize=4,
                        color=col[mc], label=f"{mc}-trained")
        ax.set_xticks([0, 1], [f"{c} melodies" for c in CULT]); ax.set_xlim(-0.3, 1.3)
        ax.set_title(v); ax.legend(fontsize=8)
    axes[0].set_ylabel("mean IC (bits/note), held-out")
    fig.suptitle("Enculturation 2x2: training culture x test culture (balanced training, 95% CI)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "enculturation_interaction.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, len(variants), figsize=(4.6 * len(variants), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, v in zip(axes, variants):
        data, labs, cols = [], [], []
        for tc in CULT:
            for mc in CULT:
                data.append(sel[(sel.variant == v) & (sel.train == mc) & (sel.test == tc)].mean_ic.values)
                labs.append(f"{tc[:3]} melody\n{mc[:3]} model"); cols.append(col[mc])
        bp = ax.boxplot(data, tick_labels=labs, patch_artist=True, showfliers=False)
        for p, c in zip(bp["boxes"], cols):
            p.set_facecolor(c); p.set_alpha(0.5)
        ax.set_title(v); ax.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel("per-melody mean IC (bits/note)")
    fig.tight_layout(); fig.savefig(out / "enculturation_ic_distributions.png", dpi=150); plt.close(fig)
    print("\nWrote results/enculturation_2x2.csv, enculturation_stats.csv and two figures")


if __name__ == "__main__":
    main()
