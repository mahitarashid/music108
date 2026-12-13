"""Information content and entropy of a predicted distribution."""
import numpy as np


def information_content(p, symbol):
    """IC(e) = -log2 p(e | context)."""
    return float(-np.log2(p[symbol]))


def entropy(p):
    """H = -sum_x p(x) log2 p(x)."""
    q = p[p > 0]
    return float(-(q * np.log2(q)).sum())


def max_entropy(alphabet_size):
    return float(np.log2(alphabet_size))


def summarize(ics, entropies):
    """Mean IC (= cross-entropy, bits/note) and mean entropy over a list of notes."""
    return {"mean_ic": float(np.mean(ics)), "mean_entropy": float(np.mean(entropies)),
            "n_notes": len(ics)}
