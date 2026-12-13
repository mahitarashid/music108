"""Viewpoint representations: turn a parsed melody into a sequence of integer symbols.

  cpitch  chromatic pitch (MIDI number)                  - not transposition invariant
  cpint   pitch interval in semitones to the next note  - transposition invariant
  kpitch  MIDI pitch minus tonic pitch class            - key-relative (octave kept)
  fpitch  MIDI pitch minus pitch class of the FINAL note - relative to where the melody ends. Robustness check:
          the notated tonic is unreliable in the Chinese corpus (most tunes do not end on it).
          Uses hindsight (the final note), so it is not a listener model.

Every representation predicts the same notes (note 2 .. note n), so information
content is comparable across representations. For cpitch/kpitch the first note is
context only; for cpint the first interval is predicted from an empty context.
"""
from dataclasses import dataclass

REPS = ("cpitch", "cpint", "kpitch", "fpitch")


def sequence(m, rep):
    if rep == "cpitch":
        return list(m["pitches"])
    if rep == "kpitch":
        return [p - m["tonic_pc"] for p in m["pitches"]]
    if rep == "fpitch":
        end_pc = m["pitches"][-1] % 12
        return [p - end_pc for p in m["pitches"]]
    if rep == "cpint":
        return list(m["intervals"])
    raise ValueError(f"unknown representation {rep!r}")


def eval_from(rep):
    """Index in the sequence of the first symbol that is predicted/scored."""
    return 0 if rep == "cpint" else 1


@dataclass(frozen=True)
class Alphabet:
    """Fixed integer alphabet [lo, hi]. Built from the WHOLE corpus (as in IDyOM) so that
    every test symbol has non-zero probability; only the alphabet, not any counts,
    is shared between train and test."""
    lo: int
    hi: int

    @property
    def size(self):
        return self.hi - self.lo + 1

    def encode(self, seq):
        return [s - self.lo for s in seq]

    def decode(self, idx):
        return idx + self.lo


def make_alphabet(melodies, rep):
    lo, hi = None, None
    for m in melodies:
        s = sequence(m, rep)
        a, b = min(s), max(s)
        lo = a if lo is None else min(lo, a)
        hi = b if hi is None else max(hi, b)
    return Alphabet(lo, hi)
