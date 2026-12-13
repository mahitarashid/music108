"""Hand-checked PPM-C tests. Run: python tests/test_markov.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from markov import PPM  # noqa: E402
from metrics import entropy  # noqa: E402

m = PPM(3, 1).fit([[0, 0, 0, 1]])  # alphabet {0,1,2}; symbol 2 never seen

# order 0: counts {0:3, 1:1}, n=4, t=2 -> p = c/6 + (2/6)*(1/3)
p0 = m.predict([])
assert np.allclose(p0, [3 / 6 + 2 / 18, 1 / 6 + 2 / 18, 2 / 18]), p0

# order 1, context (0,): followers {0:2, 1:1}, n=3, t=2 -> p = c/5 + (2/5)*p0
p1 = m.predict([0])
assert np.allclose(p1, np.array([2, 1, 0]) / 5 + 0.4 * p0), p1

# unseen context falls back to order 0
assert np.allclose(m.predict([2]), p0)

# distributions always sum to 1; entropy of uniform = log2(A)
for ctx in ([], [0], [1], [2]):
    assert abs(m.predict(ctx).sum() - 1) < 1e-12
assert abs(entropy(np.full(4, 0.25)) - 2) < 1e-12
print("all tests passed")
