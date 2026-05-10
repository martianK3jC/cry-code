#!/usr/bin/env python3
"""
Rebuild all Filipino baby-cry clips: from raw WAV folders → cleaned NumPy files + manifest.

What this file does
-------------------
One-shot entry point that runs ``preprocess_dataset`` on **Filipino** raw audio dirs from ``CONFIG``
and rewrites ``manifest.csv`` — use when you add or reorganize Philippine recordings.

This is the same cleaning pipeline as the international (Donate) corpus, just pointed at
the Filipino folder. Run it when you add new recordings or fix folder names under
data/raw/filipino_cries/.

If you skip this, training Phase 3 can still try to preprocess automatically — this script
is the manual “refresh everything” button.
"""
from __future__ import annotations

import os
import sys

# Allow imports from this same directory (config, preprocess).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CONFIG  # noqa: E402 — paths to raw + processed Filipino data
from preprocess import preprocess_dataset  # noqa: E402 — does the heavy audio cleaning


def main() -> None:
    # Folder where original .wav files live (organized by cry type subfolders).
    raw = CONFIG["raw_filipino_dir"]
    # Folder where we save one .npy file per clip + manifest.csv listing them all.
    out = CONFIG["processed_filipino_dir"]
    print(f"Raw:     {raw}")
    print(f"Output:  {out}")

    # Walk all WAVs, clean them, save .npy files, return a table of paths + labels.
    df = preprocess_dataset(raw, out)

    # Guarantee output folder exists (preprocess_dataset already creates class subdirs).
    os.makedirs(out, exist_ok=True)

    # manifest.csv = the master list training scripts use for Filipino data.
    mp = os.path.join(out, "manifest.csv")
    df.to_csv(mp, index=False)

    # Print how many clips ended up in each cry category.
    print(df.groupby("label_name").size().to_string())
    print(f"\nTotal: {len(df)}")
    print(f"Wrote: {mp}")


if __name__ == "__main__":
    main()
