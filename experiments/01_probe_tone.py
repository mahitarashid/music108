"""Experiment 1 -- simulated probe-tone test (H1).

Usage:
    python experiments/01_probe_tone.py --model markov_german markov_chinese transformer_german transformer_chinese

For each model, ask for the next-note distribution after a key-establishing context,
collapse it to 12 pitch classes (relative to the tonic) and correlate with the
Krumhansl & Kessler (1982) probe-tone profiles. Two kinds of context:
  synthetic  hand-written contexts in C major / C minor (scale, arpeggio, cadential melodies)
  openings   first N notes of held-out real melodies (10-fold CV models, split by melody)
Each is run with the long-term model alone (LTM) and with LTM + short-term model (STM).
Baseline: correlate K&K with the raw pitch-class frequencies of the training corpus.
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
from markov import PPM, combine_entropy_weighted  # noqa: E402
from representations import make_alphabet, sequence  # noqa: E402
from splits import kfold_by_melody  # noqa: E402
import neural  # noqa: E402

OCT_MEAN = 99  # octave_shift code meaning "averaged over -12, 0, +12"
PC = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
# Krumhansl & Kessler (1982) probe-tone profiles (original: Figure 2, graph only). Numbers are the standard values
# (identical to music21's key-finding weights); checked against the original figure to ~0.1 rating points.
KK = {
    "major": np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]),
    "minor": np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
}
# Key-establishing contexts as MIDI numbers in C (kpitch of a C-tonic melody == MIDI number)
CONTEXTS = {
    "major": {
        "scale_up": [60, 62, 64, 65, 67, 69, 71, 72],
        "arpeggio": [60, 64, 67, 72, 67, 64],
        "cadence_1": [64, 62, 60, 62, 64, 67, 65, 62],   # E D C D E G F D  (ends on V-ish)
        "cadence_2": [67, 65, 64, 62, 64, 65, 62, 59],   # G F E D E F D B
    },
    "minor": {
        "scale_up": [60, 62, 63, 65, 67, 68, 71, 72],    # harmonic minor
        "arpeggio": [60, 63, 67, 72, 67, 63],
        "cadence_1": [63, 62, 60, 62, 63, 67, 65, 62],
        "cadence_2": [67, 65, 63, 62, 63, 65, 62, 59],
    },
}


# ---------- model access ----------
class Predictor:
    """Next-note distribution over kpitch symbols given a kpitch context."""

    def __init__(self, ppm, alphabet, stm=False):
        self.ppm, self.alpha, self.stm = ppm, alphabet, stm

    def pc_profile(self, context):
        enc = self.alpha.encode(context)
        p = self.ppm.predict(enc[-self.ppm.K:])
        if self.stm:
            s = PPM(self.ppm.A, self.ppm.K)
            for i in range(len(enc)):
                s.add_at(enc, i)
            p = combine_entropy_weighted([p, s.predict(enc[-self.ppm.K:])])
        pcs = np.zeros(12)
        for idx, pr in enumerate(p):
            pcs[(self.alpha.decode(idx)) % 12] += pr   # kpitch = midi - tonic_pc, so mod 12 = scale degree
        return pcs


class TransformerPredictor:
    def __init__(self, model, alphabet):
        self.model, self.alpha = model, alphabet

    def pc_profile(self, context):
        p = neural.next_dist(self.model, [self.alpha.encode(context)])[0]
        return neural.pc_collapse(p, self.alpha)


def family(name):
    return name.split("_", 1)[0]


def load_markov(name):
    culture = name.split("_", 1)[1]
    d = pickle.load(open(ROOT / "results" / f"markov_{culture}.pkl", "rb"))
    assert d["rep"] == "kpitch"
    return d["model"], d["alphabet"]


# ---------- statistics ----------
def corr(profile, kk):
    r, p = stats.pearsonr(profile, kk)
    z, se = np.arctanh(r), 1 / np.sqrt(len(kk) - 3)
    return r, p, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def williams(r_jk, r_jh, r_kh, n):
    """Williams' t for two dependent correlations sharing variable j (df = n-3)."""
    det = 1 - r_jk**2 - r_jh**2 - r_kh**2 + 2 * r_jk * r_jh * r_kh
    rbar = (r_jk + r_jh) / 2
    t = (r_jk - r_jh) * np.sqrt(((n - 1) * (1 + r_kh)) /
                                (2 * ((n - 1) / (n - 3)) * det + rbar**2 * (1 - r_kh) ** 3))
    return t, 2 * stats.t.sf(abs(t), n - 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+",
                    default=["markov_german", "markov_chinese", "transformer_german", "transformer_chinese"])
    ap.add_argument("--data", default=str(ROOT / "data/processed/melodies.pkl"))
    ap.add_argument("--open-len", type=int, default=8, help="notes of each real melody used as context")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)

    mel = pickle.load(open(a.data, "rb"))
    alpha = make_alphabet(mel, config.REP)
    rows, profiles = [], {}

    def record(model, mode, source, stm, ctx_name, shift, prof):
        prof = prof / prof.sum()
        r, p, lo, hi = corr(prof, KK[mode])
        rows.append(dict(model=model, mode=mode, source=source, stm=stm, context=ctx_name,
                         octave_shift=shift, r=r, p=p, ci_lo=lo, ci_hi=hi))
        profiles[(model, mode, source, stm, ctx_name, shift)] = prof

    for name in a.model:
        fam, culture = name.split("_", 1)
        if fam not in ("markov", "transformer"):
            print(f"skipping {name}: unknown model family")
            continue
        modes = ["major", "minor"] if culture == "german" else ["major"]  # Chinese corpus is ~all major
        stms = (False, True) if fam == "markov" else (False,)            # transformer has no separate STM
        if fam == "markov":
            ppm, al = load_markov(name)
            preds = {stm: Predictor(ppm, al, stm) for stm in stms}
        else:
            tm, al = neural.load_model(ROOT / "results" / f"{name}.pt")
            preds = {False: TransformerPredictor(tm, al)}
        for stm, pred in preds.items():
            # --- synthetic contexts ---
            for mode in modes:
                per_ctx = {c: [] for c in CONTEXTS[mode]}
                for shift in (0, -12, 12):
                    allp = []
                    for cname, ctx in CONTEXTS[mode].items():
                        prof = pred.pc_profile([n + shift for n in ctx])
                        allp.append(prof)
                        per_ctx[cname].append(prof / prof.sum())
                        record(name, mode, "synthetic", stm, cname, shift, prof)
                    record(name, mode, "synthetic", stm, "ALL", shift, np.mean(allp, axis=0))
                # primary synthetic result: average over the three octave placements (shift code OCT_MEAN)
                for cname, lst in per_ctx.items():
                    record(name, mode, "synthetic", stm, cname, OCT_MEAN, np.mean(lst, axis=0))
                record(name, mode, "synthetic", stm, "ALL", OCT_MEAN,
                       np.mean([np.mean(l, axis=0) for l in per_ctx.values()], axis=0))

        # --- openings of held-out real melodies (CV: model never saw the melody) ---
        cm = [m for m in mel if m["culture"] == culture]
        acc = {(mode, stm): [] for mode in modes for stm in stms}
        if fam == "markov":
            seqs = [alpha.encode(sequence(m, config.REP)) for m in cm]
            folds = kfold_by_melody(len(cm), config.CV_FOLDS, config.SEED)
            for test_idx in folds:
                ts = set(test_idx)
                fold_ppm = PPM(alpha.size, config.MAX_ORDER).fit([s for i, s in enumerate(seqs) if i not in ts])
                for stm in stms:
                    pred = Predictor(fold_ppm, alpha, stm)
                    for i in test_idx:
                        if cm[i]["mode"] in modes and len(seqs[i]) > a.open_len:
                            ctx = [alpha.decode(s) for s in seqs[i][:a.open_len]]
                            acc[(cm[i]["mode"], stm)].append(pred.pc_profile(ctx))
        else:  # profiles were computed by neural.py --cv from the fold models that never saw the melody
            for o in pickle.load(open(ROOT / "results/cv" / f"transformer_{culture}_openings.pkl", "rb")):
                if o["mode"] in modes:
                    acc[(o["mode"], False)].append(o["profile"])
        for (mode, stm), lst in acc.items():
            record(name, mode, "openings", stm, f"first{a.open_len}_n{len(lst)}", OCT_MEAN, np.mean(lst, axis=0))

    res = pd.DataFrame(rows)

    # ---------- baseline: raw pitch-class frequency of the training corpus ----------
    base = []
    for culture in config.CULTURES:
        for mode in (["major", "minor"] if culture == "german" else ["major"]):
            sel = [m for m in mel if m["culture"] == culture and m["mode"] == mode]
            f = np.bincount(np.concatenate([m["pc_rel"] for m in sel]), minlength=12).astype(float)
            f /= f.sum()
            r, p, lo, hi = corr(f, KK[mode])
            base.append(dict(model=f"baseline_{culture}", mode=mode, source="corpus_pc_freq", stm=False,
                             context="ALL", octave_shift=OCT_MEAN, r=r, p=p, ci_lo=lo, ci_hi=hi))
            profiles[(f"baseline_{culture}", mode, "corpus_pc_freq", False, "ALL", OCT_MEAN)] = f
    res = pd.concat([res, pd.DataFrame(base)], ignore_index=True)
    res.round(4).to_csv(out / "probe_tone_correlations.csv", index=False)

    # ---------- model comparisons (Williams' test, dependent correlations) ----------
    def prof(model, mode, source, stm, ctx_prefix="ALL", shift=OCT_MEAN):
        for k, v in profiles.items():
            if k[:4] == (model, mode, source, stm) and k[4].startswith(ctx_prefix if source == "synthetic" else "")\
                    and k[5] == shift:
                return v
    comps = []
    fams = sorted({family(m) for m in a.model})
    for fam in fams:
        for source in ("synthetic", "openings"):
            for stm in ((False, True) if fam == "markov" else (False,)):
                mode = "major"
                g, c = prof(f"{fam}_german", mode, source, stm), prof(f"{fam}_chinese", mode, source, stm)
                if g is None or c is None:
                    continue
                kk = KK[mode]
                rg, rc, rgc = np.corrcoef(g, kk)[0, 1], np.corrcoef(c, kk)[0, 1], np.corrcoef(g, c)[0, 1]
                t, p = williams(rg, rc, rgc, 12)
                comps.append(dict(comparison=f"{fam}: german_model_vs_chinese_model", mode=mode, source=source,
                                  stm=stm, r_a=rg, r_b=rc, r_between_profiles=rgc, t=t, df=9, p=p))
    for model in a.model:
        fam, culture = model.split("_", 1)
        for source in ("synthetic", "openings"):
            for stm in ((False, True) if fam == "markov" else (False,)):
                for mode in (["major", "minor"] if culture == "german" else ["major"]):
                    m_, b_ = prof(model, mode, source, stm), profiles[(f"baseline_{culture}", mode, "corpus_pc_freq", False, "ALL", OCT_MEAN)]
                    kk = KK[mode]
                    rm, rb, rmb = np.corrcoef(m_, kk)[0, 1], np.corrcoef(b_, kk)[0, 1], np.corrcoef(m_, b_)[0, 1]
                    t, p = williams(rm, rb, rmb, 12)
                    comps.append(dict(comparison=f"{model}_vs_pc_frequency_baseline", mode=mode, source=source,
                                      stm=stm, r_a=rm, r_b=rb, r_between_profiles=rmb, t=t, df=9, p=p))
    if len(fams) == 2:  # transformer (a) vs Markov LTM (b), same culture
        for culture in config.CULTURES:
            for source in ("synthetic", "openings"):
                for mode in (["major", "minor"] if culture == "german" else ["major"]):
                    ta, ma = prof(f"transformer_{culture}", mode, source, False), prof(f"markov_{culture}", mode, source, False)
                    kk = KK[mode]
                    rt, rm, rtm = np.corrcoef(ta, kk)[0, 1], np.corrcoef(ma, kk)[0, 1], np.corrcoef(ta, ma)[0, 1]
                    t, p = williams(rt, rm, rtm, 12)
                    comps.append(dict(comparison=f"{culture}: transformer_vs_markov(LTM)", mode=mode, source=source,
                                      stm=False, r_a=rt, r_b=rm, r_between_profiles=rtm, t=t, df=9, p=p))
    comp = pd.DataFrame(comps)
    # Holm step-down correction across all comparisons
    pv = comp.p.values; order = np.argsort(pv); adj = np.empty(len(pv)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(pv) - rank) * pv[i]); adj[i] = min(run, 1.0)
    comp["p_holm"] = adj
    comp.round(4).to_csv(out / "probe_tone_comparisons.csv", index=False)

    # ---------- printout ----------
    show = res[(res.context == "ALL") & (res.octave_shift == OCT_MEAN) | (res.source == "openings")
               | (res.source == "corpus_pc_freq")]
    print(show.drop(columns=["octave_shift", "p"]).round(3).to_string(index=False))
    print("\nSynthetic, per context / octave shift (LTM); 99 = mean over octaves (primary):")
    print(res[(res.source == "synthetic") & (~res.stm)].pivot_table(
        index=["model", "mode", "context"], columns="octave_shift", values="r").round(3).to_string())
    print("\nComparisons (p_holm: Holm-corrected over %d tests):\n" % len(comp), comp.round(3).to_string(index=False))

    # ---------- figures: human vs model profiles (one per model family) ----------
    colors = {"german": "#1f77b4", "chinese": "#d62728"}
    norm = lambda v: (v - v.min()) / (v.max() - v.min())
    for fam in fams:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
        for i, source in enumerate(("synthetic", "openings")):
            for j, mode in enumerate(("major", "minor")):
                ax = axes[i, j]
                ax.bar(range(12), norm(KK[mode]), color="#cccccc", label="human (K&K 1982)")
                for culture in config.CULTURES:
                    pr = prof(f"{fam}_{culture}", mode, source, False)
                    if pr is None:
                        continue
                    r = np.corrcoef(pr, KK[mode])[0, 1]
                    ax.plot(range(12), norm(pr), "o-", color=colors[culture], label=f"{fam}_{culture} (r={r:.2f})")
                ax.set_xticks(range(12), PC)
                ax.set_title(f"C {mode} - {source} contexts ({'LTM' if fam == 'markov' else 'transformer'})")
                ax.legend(fontsize=8)
        axes[0, 0].set_ylabel("rescaled to 0-1"); axes[1, 0].set_ylabel("rescaled to 0-1")
        fig.tight_layout()
        fig.savefig(out / ("probe_tone_profiles.png" if fam == "markov" else f"probe_tone_profiles_{fam}.png"), dpi=150)
        plt.close(fig)
    print(f"\nWrote {out}/probe_tone_correlations.csv, probe_tone_comparisons.csv and profile figures")


if __name__ == "__main__":
    main()
