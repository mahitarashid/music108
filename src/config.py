"""Project-wide modelling choices (fixed before running the experiments)."""

CULTURES = ("german", "chinese")  # natmin is not used
REP = "kpitch"      # tonic-relative chromatic pitch: transposition-invariant, needed for probe-tone test
MAX_ORDER = 5       # one common order for both cultures (CV optimum: German 8, Chinese 4 with STM)
USE_STM = True      # long-term + short-term model for corpus-level IC/entropy evaluation
CV_FOLDS = 10
SEED = 0
