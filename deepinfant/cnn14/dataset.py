"""
PhilCry — splitting baby-cry recordings into three groups: train, validation, test.

What this file does
-------------------
Builds **train / validation / test** CSV files from the processed manifest so training and
scoring always draw from the right, reproducible subsets (stratified by cry type).

Think of this like dividing flashcards before studying:
  • TRAIN: what the computer learns from.
  • VALIDATION: a separate pile we use while learning to check we are not memorizing wrong.
  • TEST: a final pile we only score at the end — it simulates “new” cries the system has never seen in training.

The input is a “manifest”: a table listing every processed audio file and its cry type.
The output is three spreadsheet files (CSV) that other scripts read.
"""

import os
import sys
import pandas as pd  # pandas = tables / spreadsheets in Python
from sklearn.model_selection import train_test_split  # tool that splits data fairly by cry type

# Make sure Python finds config.py in this same folder when you run this script directly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG  # shared settings: split percentages, random seed, folder paths, class names


def create_splits(manifest_df: pd.DataFrame, splits_dir: str) -> dict:
    """
    Split the manifest into train / val / test while keeping each cry type balanced.

    “Stratified” means: if 20% of all clips are “hungry”, then roughly 20% of train,
    20% of val, and 20% of test are also “hungry”. That way no split is accidentally
    full of only one kind of cry.
    """
    # Read the three percentages from settings (they must add up to 100% = 1.0).
    TEST_RATIO = float(CONFIG['split_donate_test_ratio'])   # usually ~15% held out for final test
    TRAIN_RATIO = float(CONFIG['split_donate_train_ratio'])  # usually ~75% for learning
    VAL_RATIO = float(CONFIG['split_donate_val_ratio'])     # usually ~10% for tuning while learning
    _sum = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
    if abs(_sum - 1.0) > 1e-6:
        raise ValueError(
            f"split_donate_*_ratio must sum to 1.0, got {TRAIN_RATIO}+{VAL_RATIO}+{TEST_RATIO}={_sum}"
        )

    # Fixed random seed = shuffling the deck the same way every time you re-run (reproducible splits).
    SEED = CONFIG['seed']

    # Create the output folder if it does not exist yet.
    os.makedirs(splits_dir, exist_ok=True)

    # X = list of file paths (each points to a saved audio array on disk).
    # y = matching list of labels (0–4 = which cry category).
    X = manifest_df['filepath'].values
    y = manifest_df['label'].values

    # First random split: peel off the TEST group. Everyone left is “train + validation” pool.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_RATIO, random_state=SEED, stratify=y
    )

    # Second split: from the train+val pool, peel off VALIDATION; what remains is TRAIN.
    # val_fraction is “what part of the non-test pool should be validation”.
    val_fraction = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_fraction, random_state=SEED, stratify=y_trainval
    )

    # Turn numeric labels back into human-readable names (e.g. 0 → “hungry”) for the CSV columns.
    label_names = {v: k for k, v in CONFIG['label_map'].items()}

    splits = {}
    for name, X_split, y_split in [('train', X_train, y_train),
                                     ('val', X_val, y_val),
                                     ('test', X_test, y_test)]:
        # Build one spreadsheet: file path, number label, text label.
        df = pd.DataFrame({
            'filepath': X_split,
            'label': y_split,
            'label_name': [label_names[int(l)] for l in y_split],
        })
        csv_path = os.path.join(splits_dir, f'{name}.csv')
        df.to_csv(csv_path, index=False)
        splits[name] = df
        print(f"  {name}: {len(df)} samples → {csv_path}")

    return splits


def load_split(splits_dir: str, split_name: str) -> pd.DataFrame:
    """Load a previously saved train.csv, val.csv, or test.csv back into memory as a table."""
    csv_path = os.path.join(splits_dir, f'{split_name}.csv')
    return pd.read_csv(csv_path)


# When you run: python dataset.py
if __name__ == '__main__':
    print("=" * 60)
    print("PhilCry — Stratified Dataset Split")
    print("=" * 60)

    # The manifest must already exist (created by preprocess.py from raw audio).
    manifest_path = os.path.join(CONFIG['processed_donate_dir'], 'manifest.csv')

    if not os.path.exists(manifest_path):
        print(f"Manifest not found: {manifest_path}")
        print("Run preprocess.py first.")
        sys.exit(1)

    manifest_df = pd.read_csv(manifest_path)
    print(f"Loaded manifest: {len(manifest_df)} samples")
    print(f"Class distribution:")
    print(manifest_df.groupby('label_name').size().to_string())
    print()

    # Actually build the three CSV files under data/splits/.
    splits = create_splits(manifest_df, CONFIG['splits_dir'])

    print("\n--- Split Summary ---")
    for name, df in splits.items():
        print(f"\n{name} ({len(df)} samples):")
        print(df.groupby('label_name').size().to_string())
