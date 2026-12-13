"""Experiment 2 -- melodic regularities (H2, H3).

Usage:
    python experiments/02_melodic_regularities.py --model markov_german markov_chinese transformer_german transformer_chinese

All statistics use predictions on HELD-OUT melodies (10-fold CV split by melody; each
note is predicted by a model that never saw its melody). Markov models are refit per fold
here; transformer distributions come from `neural.py --cv 10 --dump-dists`.

H2  pitch proximity: mean predicted probability by interval size (-12..+12), and
    post-skip reversal: predicted P(reversal) after skips of >= N semitones (N = 3, 5, 7).
H3  regression to the mean (von Hippel & Huron 2000): skips are classified by their relation to the
    melody's median pitch; pure post-skip reversal predicts reversal in all four categories,
    regression to the mean predicts reversal for departing & crossing skips, ~50/50 for landing
    skips and CONTINUATION for approaching skips.
Corpus rates are computed on the same positions, so models and corpus are directly comparable.

Controls (added after review):
  markov0    order-0 kpitch model: pure pitch distribution, no context. Any proximity/reversal it shows comes
             from the pitch range alone (regression to the mean in its purest form).
  markovint  interval-only (cpint) model: no register information, so it can only learn a skip rule.
Median categories use both the FULL melody's median (as von Hippel & Huron) and the RUNNING median of the notes
heard so far (what a listener could know).
"""
import argparse
import pickle
import sys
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
from markov import PPM, melody_distributions  # noqa: E402
from representations import make_alphabet, sequence  # noqa: E402
from splits import kfold_by_melody  # noqa: E402

KS = np.arange(-12, 13)
CATS = ["departing", "crossing", "landing", "approaching"]
THRESHOLDS = (3, 5, 7)
PRIMARY_N = 5
N_BOOT = 1000


# ---------- obtaining held-out distributions ----------
def markov_dists(mel, alpha, stm):
    seqs = [alpha.encode(sequence(m, config.REP)) for m in mel]
    folds = kfold_by_melody(len(mel), config.CV_FOLDS, config.SEED)
    dists = {}
    for test_idx in folds:
        ts = set(test_idx)
        ppm = PPM(alpha.size, config.MAX_ORDER).fit([s for i, s in enumerate(seqs) if i not in ts])
        for i in test_idx:
            dists[mel[i]["file"]] = melody_distributions(ppm, seqs[i], 1, stm)
    return dists


def markov_dists_order(mel, alpha, K):
    seqs = [alpha.encode(sequence(m, config.REP)) for m in mel]
    folds = kfold_by_melody(len(mel), config.CV_FOLDS, config.SEED)
    dists = {}
    for test_idx in folds:
        ts = set(test_idx)
        ppm = PPM(alpha.size, K).fit([s for i, s in enumerate(seqs) if i not in ts])
        for i in test_idx:
            dists[mel[i]["file"]] = melody_distributions(ppm, seqs[i], 1, False)
    return dists


def interval_dists(mel, alpha, allmel):
    """cpint Markov (LTM) held-out predictions, converted to distributions over the next kpitch symbol."""
    ia = make_alphabet(allmel, "cpint")
    iseqs = [ia.encode(sequence(m, "cpint")) for m in mel]
    pseqs = [alpha.encode(sequence(m, config.REP)) for m in mel]
    folds = kfold_by_melody(len(mel), config.CV_FOLDS, config.SEED)
    dists = {}
    for test_idx in folds:
        ts = set(test_idx)
        ppm = PPM(ia.size, config.MAX_ORDER).fit([s for i, s in enumerate(iseqs) if i not in ts])
        for i in test_idx:
            Piv = melody_distributions(ppm, iseqs[i], 0, False)           # (n-1, A_interval)
            prev = np.asarray(pseqs[i][:-1])
            idx = prev[:, None] + (np.arange(ia.size) + ia.lo)[None, :]   # next kpitch index per interval symbol
            ok = (idx >= 0) & (idx < alpha.size)
            out = np.zeros((len(prev), alpha.size), dtype=np.float32)
            rows = np.broadcast_to(np.arange(len(prev))[:, None], idx.shape)
            out[rows[ok], idx[ok]] = Piv[ok]
            dists[mel[i]["file"]] = out
    return dists


def get_dists(name, culture, mel, alpha, allmel=None):
    fam = name.split("_")[0]
    if fam == "markov":
        return markov_dists(mel, alpha, stm=False), markov_dists(mel, alpha, stm=True)
    if fam == "markov0":
        return (markov_dists_order(mel, alpha, 0),)
    if fam == "markovint":
        return (interval_dists(mel, alpha, allmel),)
    path = ROOT / "results/cv_exp2" / f"transformer_{culture}_dists.pkl"
    return (pickle.load(open(path, "rb")),)


# ---------- per-melody sufficient statistics ----------
def melody_stats(seq, P, A):
    """seq: encoded kpitch symbols (n); P[r] = predicted distribution for note r+1 (n-1 rows).
    Returns per-melody sums for the interval profile and the skip/category tables."""
    seq = np.asarray(seq)
    n = len(seq)
    out = {}
    # --- interval profile: P(next = prev + k), prev = seq[i-1], i = 1..n-1 ---
    prev = seq[:-1]
    idx = prev[:, None] + KS[None, :]
    ok = (idx >= 0) & (idx < A)
    pk = np.where(ok, P[np.arange(n - 1)[:, None], np.clip(idx, 0, A - 1)], 0.0)
    out["iv_psum"] = pk.sum(0)
    out["iv_cnt"] = ok.sum(0).astype(float)
    actual = seq[1:] - seq[:-1]
    out["iv_actual"] = np.array([(actual == k).sum() for k in KS], dtype=float)
    out["iv_npos"] = float(n - 1)
    # --- skips: notes i = 2..n-1 whose preceding interval is a skip ---
    if n < 3:
        return out
    med_full = np.median(seq)
    med_run = np.array([np.median(seq[:j + 2]) for j in range(n - 2)])  # median of the notes heard so far
    a, b = seq[:-2], seq[1:-1]               # skip from a to b, then predict note i (= seq[2:])
    nxt = seq[2:]
    skip = b - a
    Pi = P[1:]                                # rows for notes 2..n-1
    cum = np.cumsum(Pi, axis=1)
    below = np.where(b > 0, cum[np.arange(n - 2), np.clip(b - 1, 0, A - 1)], 0.0)   # P(next < b)
    rep = Pi[np.arange(n - 2), b]                                                    # P(next == b)
    above = np.clip(1.0 - below - rep, 0.0, 1.0)                                     # P(next > b)
    up = skip > 0
    p_rev = np.where(up, below, above)
    p_cont = np.where(up, above, below)
    d = np.sign(nxt - b) * np.sign(skip)     # +1 continuation, -1 reversal, 0 repetition
    for med_name, med in (("full", med_full), ("run", med_run)):
        da, db = a - med, b - med
        cat = np.full(n - 2, "approaching", dtype=object)
        cat[(db == 0)] = "landing"
        cat[(np.sign(da) * np.sign(db) < 0)] = "crossing"
        cat[(np.sign(da) * np.sign(db) >= 0) & (np.abs(db) >= np.abs(da)) & (db != 0)] = "departing"
        for N in THRESHOLDS:
            for c in ["all"] + CATS:
                sel = (np.abs(skip) >= N) & ((cat == c) if c != "all" else True)
                out[(med_name, N, c)] = np.array([sel.sum(), p_rev[sel].sum(), p_cont[sel].sum(), rep[sel].sum(),
                                                  (d[sel] < 0).sum(), (d[sel] > 0).sum(), (d[sel] == 0).sum()],
                                                 dtype=float)
    return out


COLS = ["n", "p_rev", "p_cont", "p_rep", "a_rev", "a_cont", "a_rep"]


def aggregate(per_mel, rng):
    """Pooled rates with bootstrap-over-melodies CIs. Returns (interval table, skip table)."""
    M = len(per_mel)
    iv = {k: np.array([m[k] for m in per_mel]) for k in ("iv_psum", "iv_cnt", "iv_actual", "iv_npos")}
    prob = iv["iv_psum"].sum(0) / iv["iv_cnt"].sum(0)
    emp = iv["iv_actual"].sum(0) / iv["iv_npos"].sum()
    ivt = pd.DataFrame({"interval": KS, "mean_prob": prob, "empirical": emp})
    # per-melody |k| profile -> Spearman(|k|, prob)
    absk = np.abs(KS)
    prof = np.array([[(m["iv_psum"][absk == k].sum() / max(m["iv_cnt"][absk == k].sum(), 1)) for k in range(13)]
                     for m in per_mel])
    rho_mel = np.array([stats.spearmanr(np.arange(13), r)[0] for r in prof])
    pooled = np.array([prob[absk == k].mean() for k in range(13)])
    rho, p = stats.spearmanr(np.arange(13), pooled)
    prox = dict(spearman_pooled=rho, spearman_p=p, mean_melody_rho=np.nanmean(rho_mel),
                frac_melodies_rho_neg=np.nanmean(rho_mel < 0),
                wilcoxon_p=stats.wilcoxon(rho_mel[~np.isnan(rho_mel)]).pvalue,
                r_with_empirical=np.corrcoef(prob, emp)[0, 1])
    rows = []
    for med_name, N, c in [(mn, N, c) for mn in ("full", "run") for N in THRESHOLDS for c in ["all"] + CATS]:
        if True:
            arr = np.array([m.get((med_name, N, c), np.zeros(7)) for m in per_mel])
            tot = arr.sum(0)
            boots = np.array([arr[rng.integers(0, M, M)].sum(0) for _ in range(N_BOOT)])

            def rates(t):
                n = max(t[0], 1)
                return np.array([t[1] / n, t[2] / n, t[3] / n, t[4] / n, t[5] / n, t[6] / n,
                                 t[1] / max(t[1] + t[2], 1e-9), t[4] / max(t[4] + t[5], 1)])
            names = ["pred_rev", "pred_cont", "pred_rep", "act_rev", "act_cont", "act_rep",
                     "pred_rev_share", "act_rev_share"]
            r0 = rates(tot)
            rb = np.array([rates(b) for b in boots])
            lo, hi = np.percentile(rb, [2.5, 97.5], axis=0)
            row = dict(median=med_name, N=N, category=c, n_skips=int(tot[0]),
                       skip_rate=tot[0] / iv["iv_npos"].sum() if c == "all" else np.nan)
            for j, nm in enumerate(names):
                row[nm], row[nm + "_lo"], row[nm + "_hi"] = r0[j], lo[j], hi[j]
            rows.append(row)
    return ivt, prox, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+",
                    default=["markov_german", "markov_chinese", "transformer_german", "transformer_chinese",
                             "markov0_german", "markov0_chinese", "markovint_german", "markovint_chinese"])
    ap.add_argument("--data", default=str(ROOT / "data/processed/melodies.pkl"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    out = Path(a.out)
    allmel = pickle.load(open(a.data, "rb"))
    alpha = make_alphabet(allmel, config.REP)
    rng = np.random.default_rng(config.SEED)

    iv_rows, prox_rows, skip_rows = [], [], []
    for name in a.model:
        fam, culture = name.split("_", 1)
        mel = [m for m in allmel if m["culture"] == culture]
        seqs = {m["file"]: alpha.encode(sequence(m, config.REP)) for m in mel}
        variants = {"markov": ["LTM", "LTM+STM"], "markov0": ["order0"], "markovint": ["LTM(cpint)"],
                    "transformer": ["transformer"]}[fam]
        for label, dists in zip(variants, get_dists(name, culture, mel, alpha, allmel)):
            print(f"{name} [{label}]: analysing {len(mel)} held-out melodies", flush=True)
            per_mel = [melody_stats(seqs[m["file"]], dists[m["file"]], alpha.size) for m in mel]
            ivt, prox, skt = aggregate(per_mel, rng)
            tag = dict(model=f"{fam}", variant=label, culture=culture)
            iv_rows.append(ivt.assign(**tag))
            prox_rows.append({**tag, **prox})
            skip_rows.append(skt.assign(**tag))

    iv = pd.concat(iv_rows); prox = pd.DataFrame(prox_rows); sk = pd.concat(skip_rows)
    iv.round(5).to_csv(out / "regularities_interval_prob.csv", index=False)
    prox.round(4).to_csv(out / "regularities_proximity.csv", index=False)
    sk.round(4).to_csv(out / "regularities.csv", index=False)

    print("\nPITCH PROXIMITY (probability should fall with interval size):")
    print(prox.round(3).to_string(index=False))
    for N in THRESHOLDS:
        print(f"\nPOST-SKIP REVERSAL, skips >= {N} semitones (P(reversal) among non-repeated notes = rev_share):")
        t = sk[(sk.N == N) & (sk["median"] == "full")].copy()
        t["who"] = t.model + "/" + t.variant + "/" + t.culture
        pv = t.pivot_table(index=["culture", "category"], columns="who", values="pred_rev_share")
        act = t.groupby(["culture", "category"]).act_rev_share.first().rename("CORPUS")
        n = t.groupby(["culture", "category"]).n_skips.first().rename("n_skips")
        cols = [c for c in pv.columns]
        print(pd.concat([n, act, pv[cols]], axis=1).reindex(
            [(c, k) for c in config.CULTURES for k in ["all"] + CATS if (c, k) in act.index]).round(3).to_string())

    print(f"\nRUNNING-median categories (notes heard so far), skips >= {PRIMARY_N}:")
    t = sk[(sk.N == PRIMARY_N) & (sk["median"] == "run")].copy()
    t["who"] = t.model + "/" + t.variant + "/" + t.culture
    pv = t.pivot_table(index=["culture", "category"], columns="who", values="pred_rev_share")
    act = t.groupby(["culture", "category"]).act_rev_share.first().rename("CORPUS")
    n = t.groupby(["culture", "category"]).n_skips.first().rename("n_skips")
    print(pd.concat([n, act, pv], axis=1).reindex(
        [(c, k) for c in config.CULTURES for k in ["all"] + CATS if (c, k) in act.index]).round(3).to_string())
    print("\nSkip rate (share of positions that are skips) by threshold, corpus:")
    print(sk[(sk["median"] == "full") & (sk.category == "all")].drop_duplicates(["culture", "N"])[
        ["culture", "N", "n_skips", "skip_rate"]].round(3).to_string(index=False))

    # ---------- figures ----------
    colors = {"corpus": "black", "markov/LTM": "#8c564b", "markov/LTM+STM": "#1f77b4",
              "transformer/transformer": "#d62728", "markov0/order0": "#2ca02c", "markovint/LTM(cpint)": "#9467bd"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, culture in zip(axes, config.CULTURES):
        d0 = iv[iv.culture == culture]
        if d0.empty:
            continue
        base = d0.drop_duplicates("interval")
        ax.plot(base.interval, base.empirical, "ks", ms=6, mfc="none", label="corpus (empirical)")
        for (m, v), g in d0.groupby(["model", "variant"]):
            ax.plot(g.interval, g.mean_prob, "o", ms=4, alpha=0.8, color=colors[f"{m}/{v}"], label=f"{m} {v}")
        ax.set_yscale("log"); ax.set_xlabel("interval from previous note (semitones)")
        ax.set_title(f"{culture}: mean predicted probability by interval"); ax.legend(fontsize=8)
    axes[0].set_ylabel("probability (log)")
    fig.tight_layout(); fig.savefig(out / "regularities_interval_prob.png", dpi=150); plt.close(fig)

    for med_name, fname in (("full", "regularities_reversal_by_category.png"),
                            ("run", "regularities_reversal_by_category_running_median.png")):
      fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
      for ax, culture in zip(axes, config.CULTURES):
        t = sk[(sk.N == PRIMARY_N) & (sk.culture == culture) & (sk.category != "all") & (sk["median"] == med_name)]
        if t.empty:
            continue
        series = [("corpus", t.drop_duplicates("category"), "act_rev_share")] + \
                 [(f"{m}/{v}", g, "pred_rev_share") for (m, v), g in t.groupby(["model", "variant"])]
        w = 0.8 / len(series)
        for i, (lab, g, col) in enumerate(series):
            g = g.set_index("category").loc[CATS]
            err = np.array([g[col] - g[col + "_lo"], g[col + "_hi"] - g[col]])
            ax.bar(np.arange(4) + i * w, g[col], w, yerr=err, color=colors[lab], label=lab, capsize=2)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_xticks(np.arange(4) + 0.4 - w / 2, CATS)
        ax.set_title(f"{culture}: P(reversal), skips >= {PRIMARY_N} st, {med_name}-median categories", fontsize=9)
        ax.legend(fontsize=6)
      axes[0].set_ylabel("reversal share (reversal / (reversal + continuation))")
      fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)
    print(f"\nWrote results/regularities*.csv and figures to {out}/")


if __name__ == "__main__":
    main()
