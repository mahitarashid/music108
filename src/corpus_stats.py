"""Corpus statistics for the parsed Essen melodies.

Usage: python src/corpus_stats.py --data data/processed --out results/corpus
"""
import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PC_NAMES = ["1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7"]
KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
SKIP = 3  # semitones, for the descriptive reversal stat only


def melody_stats(m):
    p = np.array(m["pitches"])
    iv = np.array(m["intervals"])
    skips = np.where(np.abs(iv[:-1]) >= SKIP)[0]
    rev = [np.sign(iv[i + 1]) == -np.sign(iv[i]) for i in skips if iv[i + 1] != 0]
    return dict(
        file=m["file"], culture=m["culture"], subcollection=m["subcollection"],
        mode=m["mode"], n_notes=len(p), range=int(p.max() - p.min()),
        median_pitch=float(np.median(p)), mean_abs_interval=float(np.abs(iv).mean()),
        frac_repeat=float((iv == 0).mean()), frac_skip=float((np.abs(iv) >= SKIP).mean()),
        n_skips=len(rev), n_reversals=int(sum(rev)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results/corpus")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    mel = pickle.load(open(Path(a.data) / "melodies.pkl", "rb"))
    df = pd.DataFrame([melody_stats(m) for m in mel])
    cultures = ["german", "chinese", "natmin"]
    cultures = [c for c in cultures if c in set(df.culture)]

    # --- summary table ---
    g = df.groupby("culture")
    summ = pd.DataFrame({
        "melodies": g.size(),
        "notes": g.n_notes.sum(),
        "mean_len": g.n_notes.mean(),
        "median_len": g.n_notes.median(),
        "min_len": g.n_notes.min(),
        "max_len": g.n_notes.max(),
        "mean_range_semitones": g.range.mean(),
        "mean_abs_interval": g.mean_abs_interval.mean(),
        "pct_repeats": g.frac_repeat.mean() * 100,
        f"pct_skips_ge{SKIP}": g.frac_skip.mean() * 100,
        "pct_major": g["mode"].apply(lambda s: (s == "major").mean() * 100),
        "post_skip_reversal_rate": g.n_reversals.sum() / g.n_skips.sum(),
    }).loc[cultures]
    summ.round(2).to_csv(out / "summary_by_culture.csv")
    sub = df.groupby(["culture", "subcollection"]).agg(
        melodies=("file", "count"), notes=("n_notes", "sum"), mean_len=("n_notes", "mean"))
    sub.round(2).to_csv(out / "summary_by_subcollection.csv")
    print(summ.round(2).T.to_string(), "\n")
    print(sub.round(1).to_string(), "\n")

    # --- tonic-relative pitch-class distribution (major-mode melodies and all) ---
    pc, iv = {}, {}
    for c in cultures:
        for label, filt in [("all", lambda m: True), ("major", lambda m: m["mode"] == "major"),
                            ("minor", lambda m: m["mode"] == "minor")]:
            sel = [m for m in mel if m["culture"] == c and filt(m)]
            if not sel:
                continue
            counts = np.bincount(np.concatenate([m["pc_rel"] for m in sel]), minlength=12)
            pc[(c, label)] = counts / counts.sum()
        ivs = np.concatenate([m["intervals"] for m in mel if m["culture"] == c])
        ivs = ivs[np.abs(ivs) <= 12]
        iv[c] = pd.Series(ivs).value_counts(normalize=True).reindex(range(-12, 13), fill_value=0)
    pcdf = pd.DataFrame(pc, index=PC_NAMES)
    pcdf.columns = [f"{c}_{l}" for c, l in pcdf.columns]
    pcdf.round(4).to_csv(out / "pitch_class_dist.csv")
    ivdf = pd.DataFrame(iv)
    ivdf.index.name = "interval"
    ivdf.round(4).to_csv(out / "interval_dist.csv")

    # where do melodies END, relative to the notated tonic? (tests whether the tonic label is the tonal centre)
    fin = pd.DataFrame({c: pd.Series([m["pc_rel"][-1] for m in mel if m["culture"] == c]).value_counts(normalize=True)
                        for c in cultures}).reindex(range(12), fill_value=0).fillna(0)
    fin.index = PC_NAMES
    fin.round(4).to_csv(out / "final_note_degree.csv")
    print("Final note, scale degree relative to notated tonic:\n", fin.round(3).T.to_string(), "\n")

    # baseline: raw pitch-class frequency vs Krumhansl-Kessler (README Exp 1 baseline)
    rows = []
    for (c, l), v in pc.items():
        for name, prof in [("major", KK_MAJOR), ("minor", KK_MINOR)]:
            rows.append(dict(culture=c, melodies=l, kk_profile=name,
                             pearson_r=np.corrcoef(v, prof)[0, 1]))
    base = pd.DataFrame(rows)
    base.round(3).to_csv(out / "pc_freq_vs_kk.csv", index=False)
    print("Raw pc frequency vs K&K profile:\n", base.round(3).to_string(index=False), "\n")

    # --- figures ---
    colors = {"german": "#1f77b4", "chinese": "#d62728", "natmin": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(cultures)
    for i, c in enumerate(cultures):
        ax.bar(np.arange(12) + i * w, pc[(c, "all")], w, label=c, color=colors[c])
    ax.set_xticks(np.arange(12) + 0.4 - w / 2, PC_NAMES)
    ax.set_xlabel("scale degree (relative to notated tonic)")
    ax.set_ylabel("proportion of notes")
    ax.set_title("Pitch-class distribution by culture")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "pitch_class_dist.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for c in cultures:
        ax.plot(ivdf.index, ivdf[c], marker="o", ms=3, label=c, color=colors[c])
    ax.set_yscale("log")
    ax.set_xlabel("melodic interval (semitones)")
    ax.set_ylabel("proportion (log)")
    ax.set_title("Melodic interval distribution")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "interval_dist.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for c in cultures:
        axes[0].hist(df[df.culture == c].n_notes, bins=40, alpha=0.5, label=c,
                     color=colors[c], density=True)
        axes[1].hist(df[df.culture == c].range, bins=range(0, 40), alpha=0.5, label=c,
                     color=colors[c], density=True)
    axes[0].set_xlabel("notes per melody"); axes[1].set_xlabel("range (semitones)")
    axes[0].legend()
    fig.tight_layout(); fig.savefig(out / "length_range.png", dpi=150); plt.close(fig)
    print(f"Wrote tables and figures to {out}/")


if __name__ == "__main__":
    main()
