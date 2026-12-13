"""Train/test splits (always by melody) and culture balancing."""
import numpy as np


def kfold_by_melody(n_melodies, k=10, seed=0):
    """Return k lists of melody indices. A melody is in exactly one test fold."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_melodies)
    return [sorted(int(i) for i in f) for f in np.array_split(idx, k)]


def balance_by_notes(groups, seed=0):
    """Subsample each group (list of melodies) so all have ~the same total note count
    as the smallest group. Takes whole melodies; never exceeds the target."""
    rng = np.random.default_rng(seed)
    target = min(sum(m["n_notes"] for m in g) for g in groups.values())
    out = {}
    for name, g in groups.items():
        order = rng.permutation(len(g))
        kept, total = [], 0
        for i in order:
            n = g[i]["n_notes"]
            if total + n <= target:
                kept.append(g[i])
                total += n
        out[name] = kept
    return out
