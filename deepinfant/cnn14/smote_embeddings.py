"""
PhilCry — balance the training set **before** the very first training phase.

What this file does
-------------------
Embeds each training clip with a **frozen** CNN, runs SMOTE on those embedding vectors to balance
rare cry types, and saves ``train_embeddings_smote.npy`` + labels for **Phase 1** in ``train.py``.

The problem in plain words
-------------------------
Some cry types might be rare (fewer recordings). If we ignore that, the model tends to
always guess the common class. SMOTE is a standard trick: it **synthesizes** new training
examples between real ones in **feature space** (here: a 2048-number “fingerprint” that
describes the cry’s sound, produced by the frozen CNN body).

We do **not** SMOTE the raw audio — only the compact fingerprint — because that is cheap
and stable.

What you need before running this script
---------------------------------------
  1. preprocess.py + dataset.py so train.csv exists.

What this script writes
-----------------------
  train_embeddings_smote.npy — balanced fingerprint table
  train_labels_smote.npy     — matching cry labels

Important subtlety: when we compute loss weights, we still look at the **original**
unbalanced train.csv counts so rare classes stay “important” even though SMOTE added fake rows.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from imblearn.over_sampling import SMOTE  # classic imbalance library

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG, LABEL_NAMES  # number→name map for printing
from spectrogram import compute_log_mel
from model import load_pretrained_model


def compute_embeddings(model, train_df, device='cpu'):
    """
    For every training row: load 5s waveform → picture → “squeeze” to fingerprint vector.

    The model’s main CNN is treated like a camera + stencil: we only take the stencil output,
    not the final 5-way guess.
    """
    model.eval()  # inference mode (no dropout randomness)
    model.freeze_backbone()  # safety: we don’t accidentally update CNN weights here

    embeddings = []
    labels = []

    with torch.no_grad():  # no gradients needed — we are not “learning” in this loop
        for _, row in tqdm(train_df.iterrows(), total=len(train_df),
                           desc="Computing embeddings"):
            filepath = row['filepath']  # path to .npy on disk
            label = int(row['label'])   # 0..4 cry category

            waveform = np.load(filepath)
            spec = compute_log_mel(waveform)

            # Add a fake “batch of size 1” dimension the network expects.
            spec_tensor = torch.tensor(spec).float().unsqueeze(0).to(device)
            emb = model.forward_embedding(spec_tensor)
            embeddings.append(emb.cpu().numpy().flatten())
            labels.append(label)

    X = np.array(embeddings, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    print(f"  Embeddings shape: {X.shape}")
    return X, y


def apply_smote(X, y):
    """
    Oversample minority classes so every class has as many rows as the biggest class.

    SMOTE creates **new** points by interpolating between neighbors in fingerprint space.
    """
    unique, counts = np.unique(y, return_counts=True)
    max_count = counts.max()

    print(f"  Class distribution before SMOTE:")
    for cls, cnt in zip(unique, counts):
        print(f"    {LABEL_NAMES[cls]}: {cnt}")

    # SMOTE needs enough neighbors; if a class is tiny, k must shrink.
    min_class_count = counts.min()
    k = min(5, min_class_count - 1)
    print(f"  Using k_neighbors={k}")

    smote = SMOTE(k_neighbors=k, random_state=CONFIG['seed'])
    X_resampled, y_resampled = smote.fit_resample(X, y)

    unique_after, counts_after = np.unique(y_resampled, return_counts=True)
    print(f"\n  Class distribution after SMOTE:")
    for cls, cnt in zip(unique_after, counts_after):
        print(f"    {LABEL_NAMES[cls]}: {cnt}")
    print(f"  Total: {len(y_resampled)} samples")

    return X_resampled.astype(np.float32), y_resampled.astype(np.int64)


def compute_class_weights(train_df):
    """
    Build how much each class should count in the loss function (inverse frequency style).

    Rare classes get a **bigger weight** so mistakes on them hurt more.
    CONFIG can multiply per class via loss_class_weight_multipliers.
    """
    n_train = len(train_df)
    n_classes = CONFIG['n_classes']
    counts = train_df.groupby('label').size()

    weights = {}
    for label_idx in range(n_classes):
        n_k = counts.get(label_idx, 1)
        w_k = n_train / (n_classes * n_k)
        mult = CONFIG.get('loss_class_weight_multipliers') or {}
        name = LABEL_NAMES[label_idx]
        w_k *= float(mult.get(name, 1.0))
        weights[label_idx] = w_k

    print(f"\n  Class weights (from real train set, N={n_train}):")
    for idx, w in weights.items():
        print(f"    {LABEL_NAMES[idx]}: {w:.2f}")

    return weights


def run_smote_pipeline(device='cpu'):
    """One-button path: read train.csv → fingerprints → SMOTE → save files."""
    splits_dir = CONFIG['splits_dir']
    train_csv = os.path.join(splits_dir, 'train.csv')

    if not os.path.exists(train_csv):
        print(f"ERROR: {train_csv} not found. Run dataset.py first.")
        return None

    train_df = pd.read_csv(train_csv)
    print(f"  Loaded train set: {len(train_df)} samples")

    model = load_pretrained_model(device=device)

    X, y = compute_embeddings(model, train_df, device=device)

    X_smote, y_smote = apply_smote(X, y)

    emb_path = os.path.join(splits_dir, 'train_embeddings_smote.npy')
    labels_path = os.path.join(splits_dir, 'train_labels_smote.npy')
    np.save(emb_path, X_smote)
    np.save(labels_path, y_smote)
    print(f"\n  Saved embeddings: {emb_path} ({X_smote.shape})")
    print(f"  Saved labels: {labels_path} ({y_smote.shape})")

    class_weights = compute_class_weights(train_df)

    return X_smote, y_smote, class_weights


if __name__ == '__main__':
    print("=" * 60)
    print("PhilCry — SMOTE in Embedding Space")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")

    result = run_smote_pipeline(device=device)
    if result is not None:
        X, y, weights = result
        print(f"\n  ✓ SMOTE complete: {X.shape[0]} balanced samples")
