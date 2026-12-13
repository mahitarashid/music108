# Learned Expectation: Computational Models of Melodic Expectation Trained on the Essen Folksong Collection

A final project testing David Huron's claim (*Sweet Anticipation*, 2006) that melodic expectations are **learned through exposure to a musical culture** rather than innate. Two kinds of next-note prediction models are trained on folk melodies and compared against published empirical findings.

---

## Thesis

> If listeners' melodic expectations are the product of statistical learning, then models that learn only from exposure to a corpus — with no built-in music theory or Gestalt rules — should (1) reproduce the tonal hierarchy measured in human probe-tone experiments, (2) reproduce the melodic regularities Huron describes (pitch proximity, post-skip reversal) in the way von Hippel & Huron's regression-to-the-mean account predicts, and (3) show culture-specific expectations, finding melodies from an unfamiliar culture more surprising than melodies from their own.

The strongest published challenge to this thesis is Morgan et al. (2019), who find that Gestalt-like principles contribute to expectations *in addition to* statistical learning. The discussion section should address where the models fall short of human data and whether that gap points to innate constraints.

## Research questions and hypotheses

| # | Question | Hypothesis | Empirical benchmark |
|---|---|---|---|
| H1 | Do learned next-note probabilities reflect the tonal hierarchy? | Model probabilities for the 12 pitch classes after a key-establishing context correlate strongly with the probe-tone profiles. | Krumhansl & Kessler (1982) |
| H2 | Do the models learn pitch proximity and post-skip reversal? | Models assign higher probability to small intervals, and predict reversal after skips. | Huron (2006) |
| H3 | Is post-skip reversal better explained by regression to the mean? | Predicted reversal depends on where the skip lands relative to the melody's median pitch, not on the skip itself. | von Hippel & Huron (2000) |
| H4 | Are expectations culture-specific? | A model trained on German melodies finds Chinese melodies more surprising (higher mean information content) than German ones, and vice versa. | Pearce (2018) |

## Core measures

For every note *e* in a melody, each model outputs a probability distribution over the next note given the preceding context. From it we compute:

- **Information content (IC)** — how surprising the note that actually occurred was:
  `IC(e) = −log₂ p(e | context)`
- **Entropy (H)** — how uncertain the model was *before* the note arrived:
  `H = −Σₓ p(x | context) · log₂ p(x | context)`

**Link to ITPRA theory (Huron, 2006):**

| ITPRA response | Timing | Model measure |
|---|---|---|
| Tension | Before the event | Entropy (H) — uncertainty about what comes next |
| Prediction | Just after the event | Information content (IC) — reward for accurate prediction, penalty for surprise |

Entropy as a model of predictive uncertainty follows Hansen & Pearce (2014); the joint role of IC and entropy follows Cheung et al. (2019).

---

## Data: the Essen Folksong Collection

- 8,473 monophonic folk melodies encoded by Helmut Schaffrath (EsAC, from 1982), converted to Humdrum `**kern` by David Huron.
- **Download:** https://github.com/ccarh/essen-folksong-collection
- Backup sources: https://kernscores.stanford.edu, or https://github.com/humdrum-tools/humdrum-data (`make essen`).

| Culture | Folder | Subcollections (songs) |
|---|---|---|
| German | `europa/deutschl/` | erk 1700, boehme 704, ballad 687, zuccal 616, fink 566, altdeu2 316, altdeu1 309, kinder 213, allerkbd 110, dva 106 |
| Chinese | `asia/china/` | han 1223, shanxi 802, natmin 206, xinhua 10 |

**Excluded:** `deutschl/test` and `deutschl/variant` (test files and alternate versions). Decide whether `natmin` (national-minority songs) counts as "Chinese" or is analyzed separately as a third group.

**License note:** The data is copyrighted by CCARH and is fine for research use. Do **not** commit the raw `.krn` files to a public repository; `data/` is git-ignored and the setup script downloads it.

**Citation:** Schaffrath, H. (1995). *The Essen Folksong Collection in the Humdrum Kern Format* (D. Huron, Ed.). Center for Computer Assisted Research in the Humanities.

---

## Repository structure

```
melodic-expectation/
├── README.md
├── requirements.txt
├── .gitignore                  # ignores data/ and results/cache/
├── data/                       # downloaded Essen files (not committed)
│   └── processed/              # parsed note sequences (.pkl / .parquet)
├── src/
│   ├── load_essen.py           # parse .krn files with music21
│   ├── representations.py      # pitch, interval, scale degree, contour
│   ├── markov.py               # variable-order Markov (PPM) model, IDyOM-style
│   ├── neural.py               # LSTM and small transformer
│   ├── metrics.py              # IC, entropy, cross-entropy
│   └── splits.py               # train/test splits, culture balancing
├── experiments/
│   ├── 01_probe_tone.py
│   ├── 02_melodic_regularities.py
│   └── 03_enculturation.py
├── notebooks/                  # exploration and figures
├── results/                    # tables, figures, saved model outputs
└── paper/                      # final write-up
```

---

## Setup

### 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
music21
numpy
pandas
scipy
torch
matplotlib
seaborn
statsmodels
tqdm
```

### 2. Get the data

```bash
git clone https://github.com/ccarh/essen-folksong-collection.git data/essen
```

### 3. Parse and preprocess

```bash
python src/load_essen.py --in data/essen --out data/processed
```

For each `.krn` file this extracts:

- MIDI pitch sequence (rests removed, ties merged)
- Key and mode from the file's key marking (e.g. `*G:`), with `score.analyze("key")` as a fallback
- Derived features: melodic interval (semitones), scale degree / pitch class relative to tonic, contour (up / down / same)
- Metadata: culture, subcollection, title, region

Minimal parsing example:

```python
from pathlib import Path
from music21 import converter

def load_melody(path):
    s = converter.parse(path)
    k = s.analyze("key")
    notes = [n for n in s.recurse().notes if n.isNote]
    pitches = [n.pitch.midi for n in notes]
    pcs_rel = [(p - k.tonic.pitchClass) % 12 for p in pitches]
    return {"pitches": pitches, "pc_rel": pcs_rel, "mode": k.mode}

german = [load_melody(p) for p in Path("data/essen/europa/deutschl").rglob("*.krn")
          if p.parent.name not in ("test", "variant")]
```

---

## Models

Both models are trained on the same note sequences and evaluated on the same held-out melodies.

### Model A: variable-order Markov model (IDyOM-style)

Following Pearce (2018) and Pearce & Wiggins (2006):

- **Algorithm:** Prediction by Partial Matching (PPM) — blends predictions from contexts of length 0 up to a maximum order (e.g. 1–8), backing off to shorter contexts when a long context has not been seen.
- **Smoothing:** escape method C with interpolated blending (IDyOM's defaults).
- **Long-term model (LTM):** trained on the corpus — represents enculturation.
- **Short-term model (STM, optional):** trained incrementally on the melody being heard — represents within-piece learning. LTM + STM can be combined with an entropy-weighted average, as in IDyOM.
- **Viewpoints:** start with chromatic pitch (`cpitch`) and pitch interval (`cpint`); add scale degree if time allows.

If you'd rather not implement PPM from scratch, the official IDyOM (Common Lisp, https://github.com/mtpearce/idyom) can produce reference IC and entropy values to check your implementation against.

### Model B: neural network

- **LSTM:** embedding layer → 2 LSTM layers (≈128–256 units) → softmax over the pitch vocabulary.
- **Transformer (alternative):** 2–4 layers, 4 heads, causal mask, small embedding size (≈128).
- **Training:** cross-entropy loss, Adam optimizer, dropout, early stopping on a validation set.
- **Data size:** Essen is small by deep-learning standards, so keep the model small and consider transposition data augmentation to reduce overfitting.

Kern et al. (2022) compare IDyOM with the Music Transformer on melodic surprise. Use their results to frame the Markov vs. neural comparison.

### Training and evaluation protocol

```bash
python src/markov.py --train german --max-order 8 --out results/markov_german.pkl
python src/neural.py --arch lstm --train german --epochs 50 --out results/lstm_german.pt
```

- **Cross-validation:** 10-fold, splitting by melody (never split a song between train and test).
- **Model fit:** report mean IC (cross-entropy, bits per note) on held-out melodies. Lower is better.
- **Representation:** use transposition-invariant input (intervals or key-relative pitch) for the probe-tone test; record which representation each result uses.

---

## Experiments

### Experiment 1 — Simulated probe-tone test (H1)

```bash
python experiments/01_probe_tone.py --model markov_german lstm_german
```

1. Build key-establishing contexts in C major and C minor: ascending scale, tonic triad arpeggio, and short cadential melodies. Optionally also use real melody openings from the held-out set, transposed to C.
2. Ask each model for its next-note distribution and collapse it to the 12 pitch classes.
3. Correlate (Pearson r, df = 10) the 12 probabilities with the Krumhansl & Kessler (1982) profiles:

| Pitch class | C | C♯ | D | E♭ | E | F | F♯ | G | A♭ | A | B♭ | B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Major | 6.35 | 2.23 | 3.48 | 2.33 | 4.38 | 4.09 | 2.52 | 5.19 | 2.39 | 3.66 | 2.29 | 2.88 |
| Minor | 6.33 | 2.68 | 3.52 | 5.38 | 2.60 | 3.53 | 2.54 | 4.75 | 3.98 | 2.69 | 3.34 | 3.17 |

*(Check these values against the table in the original paper before reporting.)*

4. Compare the German-trained and Chinese-trained models. Because Krumhansl & Kessler's listeners were Western, the German model should fit better.
5. Baseline: correlate the profiles with the raw pitch-class frequencies of the corpus. This shows whether the models capture more than simple note counts.

**Output:** `results/probe_tone_correlations.csv` and a 12-bar profile plot comparing human ratings to the model.

### Experiment 2 — Melodic regularities (H2, H3)

```bash
python experiments/02_melodic_regularities.py --model markov_german lstm_german
```

**Pitch proximity**
- Plot the model's average predicted probability by interval size (−12 to +12 semitones).
- Test whether probability decreases as interval size increases (e.g. Spearman correlation).

**Post-skip reversal**
- Define a skip as an interval of at least N semitones. Test several thresholds (e.g. ≥3, ≥5, ≥7) and report how sensitive the results are to the choice.
- For each skip in the held-out melodies, compute the model's probability that the next note reverses direction.

**Regression to the mean** (von Hippel & Huron, 2000)
- Classify each skip by its relation to the melody's median pitch:
  - *median-departing*: moves away from the median
  - *median-crossing*: crosses the median
  - *median-landing*: lands on the median
  - *median-approaching*: moves toward the median without reaching it
- Pure post-skip reversal predicts reversal in **all four** categories. Regression to the mean predicts reversal for departing and crossing skips, roughly 50/50 for landing skips, and **continuation** for approaching skips.
- Compare the models' predicted reversal rates across the four categories, and compare them with the corpus's actual reversal rates.

**Output:** `results/regularities.csv`, interval-probability plot, reversal-by-category bar chart.

### Experiment 3 — Enculturation (H4)

```bash
python experiments/03_enculturation.py --balance notes --folds 10
```

1. **Balance the cultures.** The German set is about 2.4× larger. Subsample it so both training sets have the same number of notes. Otherwise the German model looks better just because it saw more data.
2. Train four models: {Markov, neural} × {German-trained, Chinese-trained}.
3. Evaluate each model on held-out German and held-out Chinese melodies. This gives a 2 × 2 table (training culture × test culture) of mean IC and mean entropy.
4. **Prediction:** each model has lower IC on its own culture (a crossover interaction).
5. **Statistics:** a mixed-effects model with melody as a random effect (`statsmodels`), or a permutation test on the interaction. Report effect sizes.
6. **Optional extensions:**
   - Classify a melody's culture by which model finds it less surprising (Pearce, 2018).
   - Treat `natmin` as a third group to see whether it falls between the two.
   - Simulate a "bimusical" listener by training on a German + Chinese mix.

**Output:** `results/enculturation_2x2.csv`, interaction plot, IC distributions by condition.

---

## Expected figures

1. Probe-tone profiles: human vs. model (major and minor), with r values.
2. Predicted probability by interval size.
3. Post-skip reversal rate by median category (corpus vs. models).
4. Enculturation 2 × 2 interaction plot of mean IC.
5. Example melody with note-by-note IC and entropy traces, annotated with ITPRA tension/prediction.

## Limitations to discuss

- **Notation, not performance.** Essen encodes written melodies in 12-tone equal temperament, so ornaments and tuning details are lost, especially for the Chinese songs.
- **Essen as a model of exposure.** Verosky (2023) argues Essen statistics resemble children's songs, so they model *early* musical exposure more than adult listening.
- **Western probe-tone data.** Krumhansl & Kessler's profiles come from Western listeners. There is no matching Chinese probe-tone dataset in this project.
- **Models are not listeners.** Matching human data is evidence that statistical learning is *sufficient* to produce these expectations, not proof that humans learn this way. Morgan et al. (2019) is the key counterargument.
- **Small data for neural models.** The LSTM/transformer may underfit or overfit compared with the Markov model.

## Suggested timeline

| Week | Tasks |
|---|---|
| 1 | Download and parse Essen; build representations; corpus statistics; Markov model working with cross-validated IC |
| 2 | Neural model training; Experiment 1 (probe-tone) |
| 3 | Experiment 2 (regularities, regression to the mean); Experiment 3 (enculturation) |
| 4 | Figures, statistics, write-up; frame results against published research |

---

## References

**Core peer-reviewed sources**

1. Pearce, M. T. (2018). Statistical learning and probabilistic prediction in music cognition: Mechanisms of stylistic enculturation. *Annals of the New York Academy of Sciences, 1423*(1), 378–395. https://doi.org/10.1111/nyas.13654
2. Hansen, N. C., & Pearce, M. T. (2014). Predictive uncertainty in auditory sequence processing. *Frontiers in Psychology, 5*, 1052. https://doi.org/10.3389/fpsyg.2014.01052
3. Krumhansl, C. L., & Kessler, E. J. (1982). Tracing the dynamic changes in perceived tonal organization in a spatial representation of musical keys. *Psychological Review, 89*(4), 334–368.
4. von Hippel, P., & Huron, D. (2000). Why do skips precede reversals? The effect of tessitura on melodic structure. *Music Perception, 18*(1), 59–85. https://doi.org/10.2307/40285901
5. Kern, P., Heilbron, M., de Lange, F. P., & Spaak, E. (2022). Cortical activity during naturalistic music listening reflects short-range predictions based on long-term experience. *eLife, 11*, e80935. https://doi.org/10.7554/eLife.80935

**Additional sources**

- Huron, D. (2006). *Sweet Anticipation: Music and the Psychology of Expectation*. MIT Press.
- Morgan, E., Fogel, A., Nair, A., & Patel, A. D. (2019). Statistical learning and Gestalt-like principles predict melodic expectations. *Cognition, 189*, 23–34. https://doi.org/10.1016/j.cognition.2018.12.015
- Cheung, V. K. M., Harrison, P. M. C., Meyer, L., Pearce, M. T., Haynes, J.-D., & Koelsch, S. (2019). Uncertainty and surprise jointly predict musical pleasure and amygdala, hippocampus, and auditory cortex activity. *Current Biology, 29*(23), 4084–4092. https://doi.org/10.1016/j.cub.2019.09.067
- Pearce, M. T., & Wiggins, G. A. (2006). Expectation in melody: The influence of context and learning. *Music Perception, 23*(5), 377–405.
- Verosky, N. J. (2023). Essen as a corpus of early musical experience. *Empirical Musicology Review, 17*(2). https://doi.org/10.18061/emr.v17i2.9266
- Wu, S.-L., & Yang, Y.-H. (2020). The Jazz Transformer on the front line: Exploring the shortcomings of AI-composed music through quantitative measures. *Proceedings of ISMIR 2020*. https://doi.org/10.48550/arxiv.2008.01307
- Schaffrath, H. (1995). *The Essen Folksong Collection in the Humdrum Kern Format* (D. Huron, Ed.). CCARH.

## Acknowledgments

Project advised by Jeremy Wagner (CNMAT). Data from CCARH, Stanford University.
