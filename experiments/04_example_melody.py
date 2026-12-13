"""Figure 5: one held-out German melody with note-by-note information content (IC) and entropy,
annotated with Huron's ITPRA responses (Tension = entropy before the note, Prediction = IC after it).

Usage: python experiments/04_example_melody.py [--file E0001.krn]

Both traces come from models that never saw the melody: Markov (LTM+STM) is refit without it
(leave-one-melody-out); the transformer distributions are the 10-fold CV held-out predictions.
"""
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
from markov import PPM, melody_distributions  # noqa: E402
from metrics import entropy  # noqa: E402
from representations import make_alphabet, sequence  # noqa: E402


def traces(P, seq):
    """IC and entropy per scored note (notes 2..n); P rows are distributions for those notes."""
    ic = np.array([-np.log2(P[r, seq[r + 1]]) for r in range(len(P))])
    h = np.array([entropy(P[r].astype(float)) for r in range(len(P))])
    return ic, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="melody file name (default: chosen automatically)")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    allmel = pickle.load(open(ROOT / "data/processed/melodies.pkl", "rb"))
    alpha = make_alphabet(allmel, config.REP)
    ger = [m for m in allmel if m["culture"] == "german"]
    tdist = pickle.load(open(ROOT / "results/cv_exp2/transformer_german_dists.pkl", "rb"))
    enc = lambda m: alpha.encode(sequence(m, config.REP))

    if a.file:
        mel = next(m for m in ger if m["file"] == a.file)
    else:  # medium-length melody (no leaps > 7 semitones) with the largest IC spike relative to its median
        best, mel = -1, None
        seqs = {m["file"]: enc(m) for m in ger}
        for m in ger:
            # no leap > 7 semitones: a single octave mis-encoding in the source file would otherwise
            # masquerade as a large "surprise"
            if 28 <= m["n_notes"] <= 40 and max(abs(i) for i in m["intervals"]) <= 7:
                ic = -np.log2(tdist[m["file"]][np.arange(m["n_notes"] - 1), seqs[m["file"]][1:]])
                score = np.max(ic) - np.median(ic)
                if score > best:
                    best, mel = score, m
    seq = enc(mel)
    train = [enc(m) for m in ger if m["file"] != mel["file"]]
    ppm = PPM(alpha.size, config.MAX_ORDER).fit(train)
    Pm = melody_distributions(ppm, seq, 1, use_stm=True)
    Pt = tdist[mel["file"]]
    icm, hm = traces(Pm, seq)
    ict, ht = traces(Pt, seq)
    x = np.arange(2, len(seq) + 1)  # note numbers 2..n
    pitches = np.array(mel["pitches"])

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [1.1, 1, 1]})
    ax = axes[0]
    ax.step(np.arange(1, len(pitches) + 1), pitches, where="mid", color="k")
    ax.plot(np.arange(1, len(pitches) + 1), pitches, "ko", ms=3)
    ax.set_ylabel("pitch (MIDI)")
    ax.set_title(f"{mel['title']}  ({mel['file']}, held out from training)", fontsize=10)

    ax = axes[1]
    ax.plot(x, hm, "o-", ms=3, color="#1f77b4", label="Markov (LTM+STM)")
    ax.plot(x, ht, "s-", ms=3, color="#d62728", label="transformer")
    ax.set_ylabel("entropy H (bits)\nTENSION: uncertainty\nbefore the note")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_ylim(top=4.3)
    ih = int(np.argmax(ht))
    ax.annotate("T: high uncertainty,\nstrong tension before this note", (x[ih], ht[ih]),
                xytext=(x[ih] - 12, ht[ih] + 0.45), fontsize=8, arrowprops=dict(arrowstyle="->"))

    ax = axes[2]
    ax.plot(x, icm, "o-", ms=3, color="#1f77b4")
    ax.plot(x, ict, "s-", ms=3, color="#d62728")
    ax.set_ylabel("information content IC (bits)\nPREDICTION: surprise\nafter the note")
    ax.set_xlabel("note number")
    ii = int(np.argmax(ict))
    ax.annotate("P: surprising note,\nprediction penalty", (x[ii], ict[ii]),
                xytext=(x[ii] + 2, ict[ii] - 1.5), fontsize=8, arrowprops=dict(arrowstyle="->"))
    lo_i = int(np.argmin(ict[2:])) + 2
    ax.annotate("P: expected note,\nprediction reward", (x[lo_i], ict[lo_i]),
                xytext=(x[lo_i] - 9, ict[lo_i] + 4.5), fontsize=8, arrowprops=dict(arrowstyle="->"))
    fig.tight_layout()
    fig.savefig(Path(a.out) / "example_melody_ic_entropy.png", dpi=150)
    print(mel["file"], mel["title"], f"({len(seq)} notes)")
    print(f"mean IC  Markov {icm.mean():.2f}  transformer {ict.mean():.2f};  "
          f"mean H  Markov {hm.mean():.2f}  transformer {ht.mean():.2f};  "
          f"r(IC Markov, IC transformer) = {np.corrcoef(icm, ict)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
