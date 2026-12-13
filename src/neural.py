"""Model B: small causal transformer for next-note prediction (key-relative pitch, `kpitch`).

Same task and protocol as the Markov model: predict note i from notes < i, score notes
2..n (the first note is context only), 10-fold CV split by melody, early stopping on a
validation split carved out of each training set.

Usage:
    python src/neural.py --arch transformer --train german --epochs 50 --out results/transformer_german.pt
    python src/neural.py --arch transformer --train german --cv 10      # CV IC/entropy + held-out openings
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from markov import cv_summary
from representations import Alphabet, eval_from, make_alphabet, sequence
from splits import kfold_by_melody

MAX_LEN = 520  # longest melody is 502 notes
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")  # 2x faster than CPU here


class MelodyTransformer(nn.Module):
    def __init__(self, vocab, d_model=128, n_heads=4, n_layers=3, d_ff=256, dropout=0.2):
        super().__init__()
        self.vocab, self.bos = vocab, vocab  # token `vocab` = start-of-melody
        self.emb = nn.Embedding(vocab + 1, d_model)
        self.pos = nn.Embedding(MAX_LEN, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        T = x.size(1)
        h = self.drop(self.emb(x) + self.pos(torch.arange(T, device=x.device)))
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        return self.out(self.ln(self.enc(h, mask=mask, is_causal=True)))  # right-padding never leaks (causal)


def make_batch(seqs, bos):
    """x = [BOS, s0..s_{n-2}], y = [s0..s_{n-1}], right-padded (y pad = -100)."""
    n = max(len(s) for s in seqs)
    x = torch.full((len(seqs), n), bos, dtype=torch.long)
    y = torch.full((len(seqs), n), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, 1:len(s)] = torch.tensor(s[:-1])
        y[i, :len(s)] = torch.tensor(s)
    return x.to(DEVICE), y.to(DEVICE)


def batches(seqs, size, shuffle, rng):
    if not shuffle:
        order = np.argsort([len(s) for s in seqs])
        for i in range(0, len(order), size):
            yield [seqs[j] for j in order[i:i + size]]
        return
    # length-bucketed shuffling: sort within random chunks to cut padding, then shuffle batches
    perm = rng.permutation(len(seqs))
    chunk = size * 20
    groups = []
    for c in range(0, len(perm), chunk):
        part = sorted(perm[c:c + chunk], key=lambda j: len(seqs[j]))
        groups += [part[i:i + size] for i in range(0, len(part), size)]
    for g in rng.permutation(len(groups)):
        yield [seqs[j] for j in groups[g]]


@torch.no_grad()
def val_loss_bits(model, seqs, start=1, size=64):
    model.eval()
    tot, n = 0.0, 0
    for b in batches(seqs, size, False, None):
        x, y = make_batch(b, model.bos)
        y = y.clone(); y[:, :start] = -100
        tot += F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=-100, reduction="sum").item()
        n += (y != -100).sum().item()
    return tot / n / np.log(2)


def train_model(train_seqs, val_seqs, A, hp, seed=0, verbose=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MelodyTransformer(A, hp["d_model"], hp["heads"], hp["layers"], hp["d_ff"], hp["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    best, best_state, bad = 1e9, None, 0
    for ep in range(hp["epochs"]):
        model.train()
        for b in batches(train_seqs, hp["batch"], True, rng):
            if hp["octave_aug"]:  # random register shift by +-1 octave (kpitch stays key-relative)
                b = [shift_octave(s, A, rng) for s in b]
            x, y = make_batch(b, model.bos)
            loss = F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=-100)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = val_loss_bits(model, val_seqs)
        if verbose:
            print(f"  epoch {ep + 1:2d} val {v:.4f} bits/note", flush=True)
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    model.best_val_bits, model.epochs_run = best, ep + 1
    return model


def shift_octave(seq, A, rng):
    k = int(rng.choice([-12, 0, 12]))
    if k and 0 <= min(seq) + k and max(seq) + k < A:
        return [s + k for s in seq]
    return seq


@torch.no_grad()
def score(model, seqs, start=1, size=64):
    """Per-melody IC (bits) and entropy arrays for notes start..end."""
    model.eval()
    out = {}
    order = np.argsort([len(s) for s in seqs])
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        x, y = make_batch([seqs[j] for j in idx], model.bos)
        lp2 = F.log_softmax(model(x), -1) / np.log(2)  # bits
        for r, j in enumerate(idx):
            n = len(seqs[j])
            lp = lp2[r, start:n]
            ic = -lp.gather(1, y[r, start:n].unsqueeze(1)).squeeze(1)
            h = -(torch.exp2(lp) * lp).sum(1)  # lp is in bits
            out[j] = (ic.cpu().numpy(), h.cpu().numpy())
    return [out[j] for j in range(len(seqs))]


@torch.no_grad()
def distributions(model, seqs, start=1, size=64):
    """Full predicted distribution (probabilities over the alphabet) at every scored note:
    one float32 array (n - start, A) per melody."""
    model.eval()
    out = {}
    order = np.argsort([len(s) for s in seqs])
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        x, _ = make_batch([seqs[j] for j in idx], model.bos)
        pr = F.softmax(model(x), -1).cpu().numpy()
        for r, j in enumerate(idx):
            out[j] = pr[r, start:len(seqs[j])].astype(np.float32)
    return [out[j] for j in range(len(seqs))]


@torch.no_grad()
def next_dist(model, contexts):
    """Next-note distribution (rows) after each context (list of encoded symbol lists)."""
    model.eval()
    res = []
    for c in contexts:
        x = torch.tensor([[model.bos] + list(c)], device=DEVICE)
        res.append(F.softmax(model(x)[0, -1], -1).cpu().numpy())
    return np.array(res)


def pc_collapse(p, alphabet):
    """12 pitch-class (scale-degree) probabilities from a kpitch distribution."""
    pcs = np.zeros(12)
    for idx, pr in enumerate(p):
        pcs[alphabet.decode(idx) % 12] += pr
    return pcs


def load_model(path):
    d = torch.load(path, weights_only=False)
    hp = d["hp"]
    m = MelodyTransformer(d["alphabet"].size, hp["d_model"], hp["heads"], hp["layers"], hp["d_ff"], hp["dropout"])
    m.load_state_dict(d["state"])
    return m.to(DEVICE).eval(), d["alphabet"]


DEFAULT_HP = dict(d_model=128, heads=4, layers=3, d_ff=256, dropout=0.2, lr=2e-3, wd=0.01,
                  batch=64, epochs=100, patience=8, octave_aug=False)


def split_val(idx, frac, seed):
    rng = np.random.default_rng(seed)
    idx = list(rng.permutation(idx))
    nv = max(1, int(len(idx) * frac))
    return idx[nv:], idx[:nv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/melodies.pkl")
    ap.add_argument("--arch", default="transformer", choices=["transformer"])
    ap.add_argument("--train", required=True)
    ap.add_argument("--epochs", type=int, default=DEFAULT_HP["epochs"])
    ap.add_argument("--layers", type=int, default=DEFAULT_HP["layers"])
    ap.add_argument("--d-model", type=int, default=DEFAULT_HP["d_model"])
    ap.add_argument("--dropout", type=float, default=DEFAULT_HP["dropout"])
    ap.add_argument("--lr", type=float, default=DEFAULT_HP["lr"])
    ap.add_argument("--octave-aug", action="store_true")
    ap.add_argument("--cv", type=int, default=0)
    ap.add_argument("--folds-only", type=int, nargs="+", help="run only these fold numbers (testing)")
    ap.add_argument("--open-len", type=int, default=8)
    ap.add_argument("--dump-dists", action="store_true", help="save held-out predicted distributions (Experiment 2)")
    ap.add_argument("--out")
    ap.add_argument("--cv-out", default="results/cv")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    hp = dict(DEFAULT_HP, epochs=a.epochs, layers=a.layers, d_model=a.d_model, dropout=a.dropout,
              lr=a.lr, octave_aug=a.octave_aug)

    allmel = pickle.load(open(a.data, "rb"))
    mel = [m for m in allmel if m["culture"] == a.train]
    alpha = make_alphabet(allmel, config.REP)
    seqs = [alpha.encode(sequence(m, config.REP)) for m in mel]
    start = eval_from(config.REP)
    print(f"{a.train}: {len(mel)} melodies; vocab {alpha.size}; hp {hp}", flush=True)

    if a.cv:
        folds = kfold_by_melody(len(mel), a.cv, config.SEED)
        rows, openings, dists = [], [], {}
        for f, test_idx in enumerate(folds):
            if a.folds_only is not None and f not in a.folds_only:
                continue
            t0 = time.time()
            ts = set(test_idx)
            tr, va = split_val([i for i in range(len(mel)) if i not in ts], 0.1, config.SEED + f)
            model = train_model([seqs[i] for i in tr], [seqs[i] for i in va], alpha.size, hp, config.SEED + f, a.verbose)
            for i, (ic, h) in zip(test_idx, score(model, [seqs[i] for i in test_idx], start)):
                rows.append({"file": mel[i]["file"], "subcollection": mel[i]["subcollection"], "fold": f,
                             "n_pred": len(ic), "sum_ic": ic.sum(), "mean_ic": ic.mean(), "mean_entropy": h.mean()})
            if a.dump_dists:
                for i, d in zip(test_idx, distributions(model, [seqs[i] for i in test_idx], start)):
                    dists[mel[i]["file"]] = d
            ok = [i for i in test_idx if len(seqs[i]) > a.open_len]
            P = next_dist(model, [seqs[i][:a.open_len] for i in ok])
            openings += [{"file": mel[i]["file"], "mode": mel[i]["mode"], "profile": pc_collapse(p, alpha)}
                         for i, p in zip(ok, P)]
            fdf = pd.DataFrame([r for r in rows if r["fold"] == f])
            print(f"fold {f}: {fdf.sum_ic.sum() / fdf.n_pred.sum():.4f} bits/note  "
                  f"(val {model.best_val_bits:.4f}, {model.epochs_run} epochs, {time.time() - t0:.0f}s)", flush=True)
        df = pd.DataFrame(rows)
        s = {"culture": a.train, "rep": config.REP, "model": "transformer", **cv_summary(df)}
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
        if a.folds_only is None:
            Path(a.cv_out).mkdir(parents=True, exist_ok=True)
            df.to_csv(Path(a.cv_out) / f"{a.train}_{config.REP}_transformer.csv", index=False)
            pd.DataFrame([s]).to_csv(Path(a.cv_out) / f"summary_{a.train}_transformer.csv", index=False)
            pickle.dump(openings, open(Path(a.cv_out) / f"transformer_{a.train}_openings.pkl", "wb"))
            if a.dump_dists:
                pickle.dump(dists, open(Path(a.cv_out) / f"transformer_{a.train}_dists.pkl", "wb"))

    if a.out:  # model fitted on ALL melodies of the culture (10% held out for early stopping)
        tr, va = split_val(list(range(len(mel))), 0.1, config.SEED)
        model = train_model([seqs[i] for i in tr], [seqs[i] for i in va], alpha.size, hp, config.SEED, a.verbose)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "hp": hp, "alphabet": alpha, "rep": config.REP,
                    "culture": a.train, "val_bits": model.best_val_bits}, a.out)
        print(f"saved {a.out} (val {model.best_val_bits:.4f} bits/note, {model.epochs_run} epochs)")


if __name__ == "__main__":
    main()
