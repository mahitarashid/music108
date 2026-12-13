"""Parse Essen Folksong Collection .krn files (German + Chinese) with music21.

Usage:
    python src/load_essen.py --in humdrum-data/songs/folksongs/essen --out data/processed
"""
import argparse
import pickle
import re
import warnings
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from music21 import converter, pitch
from tqdm import tqdm

# culture -> (relative folder, subcollections)
CULTURES = {
    "german": "europa/deutschl",
    "chinese": "asia/china",
}
EXCLUDE_DIRS = {"test", "variant", "natmin"}  # test files, alternate versions, national-minority songs (not used)

KEY_RE = re.compile(r"^\*([A-Ga-g][#-]*):([a-z]*)\s*$")


def read_metadata(path):
    """Pull title / region / id from the !!! reference records."""
    meta = {"title": None, "region": None, "sct": None, "key_tandem": None}
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if line.startswith("!!!OTL:"):
            meta["title"] = line[7:].strip()
        elif line.startswith("!!!ARE:"):
            meta["region"] = line[7:].strip()
        elif line.startswith("!!!SCT:"):
            meta["sct"] = line[7:].strip()
        elif meta["key_tandem"] is None:
            m = KEY_RE.match(line)
            if m:
                meta["key_tandem"] = (m.group(1), m.group(2))
    return meta


def load_melody(args):
    path, culture, subcollection = args
    path = Path(path)
    try:
        meta = read_metadata(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = converter.parse(str(path), format="humdrum")
            s = s.stripTies(inPlace=False)
        notes = [n for n in s.recurse().notes if n.isNote]  # rests excluded
        if len(notes) < 2:
            return {"path": str(path), "error": "fewer than 2 notes"}

        if meta["key_tandem"] is not None:
            tonic_name, suffix = meta["key_tandem"]
            tonic_pc = pitch.Pitch(tonic_name.upper() if len(tonic_name) == 1 else
                                   tonic_name[0].upper() + tonic_name[1:]).pitchClass
            mode = "minor" if tonic_name[0].islower() else "major"
            if suffix:
                mode = suffix  # modal marking, e.g. dor, mix
            key_source = "tandem"
        else:
            k = s.analyze("key")
            tonic_pc, mode, key_source = k.tonic.pitchClass, k.mode, "analyzed"

        pitches = [int(n.pitch.midi) for n in notes]
        durations = [float(n.duration.quarterLength) for n in notes]
        pc_rel = [(p - tonic_pc) % 12 for p in pitches]
        intervals = [b - a for a, b in zip(pitches, pitches[1:])]
        contour = ["up" if i > 0 else "down" if i < 0 else "same" for i in intervals]
        return {
            "path": str(path),
            "file": path.name,
            "culture": culture,
            "subcollection": subcollection,
            "title": meta["title"],
            "region": meta["region"],
            "sct": meta["sct"],
            "tonic_pc": tonic_pc,
            "mode": mode,
            "key_source": key_source,
            "pitches": pitches,
            "durations": durations,
            "pc_rel": pc_rel,
            "intervals": intervals,
            "contour": contour,
            "n_notes": len(pitches),
        }
    except Exception as e:  # keep going; report at the end
        return {"path": str(path), "error": f"{type(e).__name__}: {e}"}


def collect_files(root):
    jobs = []
    for culture, rel in CULTURES.items():
        base = Path(root) / rel
        for sub in sorted(p for p in base.iterdir() if p.is_dir()):
            if sub.name in EXCLUDE_DIRS:
                continue
            for f in sorted(sub.glob("*.krn")):
                jobs.append((f, culture, sub.name))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Essen root (contains europa/ and asia/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="parse only N files (testing)")
    a = ap.parse_args()

    jobs = collect_files(a.inp)
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"Parsing {len(jobs)} files...")
    with Pool(a.workers) as pool:
        results = list(tqdm(pool.imap(load_melody, jobs, chunksize=20), total=len(jobs)))

    good = [r for r in results if "error" not in r]
    bad = [r for r in results if "error" in r]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "melodies.pkl", "wb") as f:
        pickle.dump(good, f)
    df = pd.DataFrame(good)
    df.drop(columns=["pitches", "durations", "pc_rel", "intervals", "contour"]).to_csv(
        out / "melodies_meta.csv", index=False)
    if bad:
        pd.DataFrame(bad).to_csv(out / "parse_errors.csv", index=False)

    print(f"\nParsed {len(good)} melodies, {len(bad)} failed.")
    print(df.groupby(["culture", "subcollection"]).agg(
        melodies=("file", "count"), notes=("n_notes", "sum")).to_string())
    print("\nmode counts:\n", df.groupby("culture")["mode"].value_counts().to_string())
    print("\nkey source:\n", df["key_source"].value_counts().to_string())


if __name__ == "__main__":
    main()
