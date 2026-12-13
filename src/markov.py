"""Variable-order Markov model (PPM, IDyOM-style).

Prediction by Partial Matching with escape method C and interpolated blending:
    p_k(s) = c(s|ctx_k)/(n+t) + t/(n+t) * p_{k-1}(s)
where n = total count in the context, t = number of distinct symbols seen in it.
p_{-1} is uniform over the (fixed) alphabet. No exclusion, no update exclusion
(IDyOM long-term-model defaults).

Optional short-term model (STM): a fresh PPM model trained incrementally on the melody
being heard, combined with the LTM by an entropy-weighted average (IDyOM, bias b=1).

Usage:
    python src/markov.py --train german --max-order 8 --out results/markov_german.pkl
    python src/markov.py --train german --rep cpitch cpint --max-order 8 --cv 10
    python src/markov.py --train german --rep cpint --sweep --cv 10
"""
import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config
from metrics import entropy, max_entropy
from representations import REPS, eval_from, make_alphabet, sequence
from splits import kfold_by_melody


class PPM:
    def __init__(self, alphabet_size, max_order):
        self.A = alphabet_size
        self.K = max_order
        self.tables = [dict() for _ in range(max_order + 1)]  # order -> ctx tuple -> {sym: count}

    def add_at(self, seq, i):
        """Count symbol seq[i] in every context of order 0..K that precedes it."""
        s = seq[i]
        for k in range(min(i, self.K) + 1):
            d = self.tables[k].setdefault(tuple(seq[i - k:i]), {})
            d[s] = d.get(s, 0) + 1

    def fit(self, seqs):
        for seq in seqs:
            for i in range(len(seq)):
                self.add_at(seq, i)
        return self

    def predict(self, context):
        """Probability distribution (numpy vector over the alphabet) of the next symbol."""
        dist = np.full(self.A, 1.0 / self.A)
        L = len(context)
        for k in range(min(L, self.K) + 1):
            d = self.tables[k].get(tuple(context[L - k:]))
            if d is None:
                break  # longer contexts cannot have been seen either
            n = sum(d.values())
            t = len(d)
            dist *= t / (n + t)
            for s, c in d.items():
                dist[s] += c / (n + t)
        return dist


def combine_entropy_weighted(dists, bias=1.0):
    """IDyOM-style weighted arithmetic mean; lower-entropy models get more weight."""
    hmax = max_entropy(len(dists[0]))
    w = np.array([(max(entropy(d), 1e-3) / hmax) ** (-bias) for d in dists])
    return sum(wi * d for wi, d in zip(w, dists)) / w.sum()


def score_melody(ltm, seq, start, use_stm=False):
    """IC and entropy for every predicted note of one encoded melody."""
    K = ltm.K
    stm = PPM(ltm.A, K) if use_stm else None
    if stm is not None:
        for i in range(start):  # symbols before `start` are context only
            stm.add_at(seq, i)
    ics, hs = [], []
    for i in range(start, len(seq)):
        ctx = seq[max(0, i - K):i]
        p = ltm.predict(ctx)
        if stm is not None:
            p = combine_entropy_weighted([p, stm.predict(ctx)])
        ics.append(-np.log2(p[seq[i]]))
        hs.append(entropy(p))
        if stm is not None:
            stm.add_at(seq, i)
    return np.array(ics), np.array(hs)


def melody_distributions(ltm, seq, start, use_stm=False):
    """Predicted distribution at every scored note: float32 array (n - start, A)."""
    K = ltm.K
    stm = PPM(ltm.A, K) if use_stm else None
    if stm is not None:
        for i in range(start):
            stm.add_at(seq, i)
    out = []
    for i in range(start, len(seq)):
        ctx = seq[max(0, i - K):i]
        p = ltm.predict(ctx)
        if stm is not None:
            p = combine_entropy_weighted([p, stm.predict(ctx)])
            stm.add_at(seq, i)
        out.append(p)
    return np.array(out, dtype=np.float32)


def _run_fold(args):
    fold, train_seqs, test_items, A, K, start, use_stm = args
    ltm = PPM(A, K).fit(train_seqs)
    rows = []
    for key, seq in test_items:
        ics, hs = score_melody(ltm, seq, start, use_stm)
        rows.append({**key, "fold": fold, "n_pred": len(ics),
                     "sum_ic": ics.sum(), "mean_ic": ics.mean(), "mean_entropy": hs.mean()})
    return rows


def cross_validate(melodies, rep, max_order, alphabet, k=10, seed=0, use_stm=False, workers=None):
    """k-fold CV split by melody. Returns a per-melody DataFrame of held-out IC/entropy."""
    seqs = [alphabet.encode(sequence(m, rep)) for m in melodies]
    start = eval_from(rep)
    folds = kfold_by_melody(len(melodies), k, seed)
    jobs = []
    for f, test_idx in enumerate(folds):
        ts = set(test_idx)
        train = [seqs[i] for i in range(len(seqs)) if i not in ts]
        test = [({"file": melodies[i]["file"], "subcollection": melodies[i]["subcollection"]}, seqs[i])
                for i in test_idx]
        jobs.append((f, train, test, alphabet.size, max_order, start, use_stm))
    with Pool(workers or min(k, 8)) as pool:
        rows = [r for fold_rows in pool.imap(_run_fold, jobs) for r in fold_rows]
    return pd.DataFrame(rows)


def cv_summary(df):
    return {"bits_per_note": float(df.sum_ic.sum() / df.n_pred.sum()),  # note-weighted cross-entropy
            "melody_mean_ic": df.mean_ic.mean(),
            "melody_sem_ic": df.mean_ic.std() / np.sqrt(len(df)),
            "mean_entropy": (df.mean_entropy * df.n_pred).sum() / df.n_pred.sum(),
            "n_melodies": len(df), "n_notes": int(df.n_pred.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/melodies.pkl")
    ap.add_argument("--train", required=True, help="culture: german | chinese")
    ap.add_argument("--rep", nargs="+", default=[config.REP], choices=REPS)
    ap.add_argument("--max-order", nargs="+", type=int, default=[config.MAX_ORDER])
    ap.add_argument("--sweep", action="store_true", help="CV over max orders 1..8")
    ap.add_argument("--stm", action="store_true", help="add the short-term model")
    ap.add_argument("--cv", type=int, default=0, help="k-fold CV (0 = skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="save a model fitted on ALL melodies of the culture (.pkl)")
    ap.add_argument("--cv-out", default="results/cv")
    a = ap.parse_args()

    allmel = pickle.load(open(a.data, "rb"))
    mel = [m for m in allmel if m["culture"] == a.train]
    orders = list(range(1, 9)) if a.sweep else a.max_order
    print(f"{a.train}: {len(mel)} melodies, {sum(m['n_notes'] for m in mel)} notes")

    summary = []
    for rep in a.rep:
        alpha = make_alphabet(allmel, rep)  # corpus-wide alphabet
        if a.cv:
            for K in orders:
                df = cross_validate(mel, rep, K, alpha, a.cv, a.seed, a.stm)
                s = {"culture": a.train, "rep": rep, "max_order": K, "stm": a.stm, **cv_summary(df)}
                summary.append(s)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
                Path(a.cv_out).mkdir(parents=True, exist_ok=True)
                df.to_csv(Path(a.cv_out) / f"{a.train}_{rep}_o{K}{'_stm' if a.stm else ''}.csv", index=False)
        if a.out:
            K = orders[-1]
            model = PPM(alpha.size, K).fit([alpha.encode(sequence(m, rep)) for m in mel])
            path = Path(a.out)
            if len(a.rep) > 1:
                path = path.with_name(f"{path.stem}_{rep}{path.suffix}")
            path.parent.mkdir(parents=True, exist_ok=True)
            pickle.dump({"rep": rep, "alphabet": alpha, "model": model, "culture": a.train}, open(path, "wb"))
            print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
    if summary:
        Path(a.cv_out).mkdir(parents=True, exist_ok=True)
        tag = "_".join(a.rep)
        pd.DataFrame(summary).to_csv(Path(a.cv_out) / f"summary_{a.train}_{tag}{'_stm' if a.stm else ''}.csv", index=False)


if __name__ == "__main__":
    main()
