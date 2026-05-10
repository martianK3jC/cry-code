"""
PhilCry — 3-phase fine-tuning for the infant cry classifier.

What this file does
-------------------
Runs **Phase 1** (head + SMOTE embeddings), **Phase 2** (Donate waveforms + aug), and **Phase 3**
(Filipino fine-tune with optional replay); saves checkpoints under ``CONFIG`` checkpoint paths.

High-level flow
---------------
  Phase 1  Head only, frozen backbone, training on **SMOTE-balanced embeddings**
           (see smote_embeddings.py). Validation still uses real spectrograms.
  Phase 2  Unfreeze last **two** conv blocks + head; Donate **waveforms** + aug;
           weighted CE from real train class counts.
  Phase 3  Filipino adaptation: unfreeze last **one** block + head; optional Donate
           **replay** in the batch sampler; checkpoint on Filipino val macro-F1
           (or joint / val_loss — see CONFIG).

Entry points
------------
  python train.py --phase all|1|2|3
  run_pipeline.py (from parent deepinfant/) chains preprocess…export and calls train.
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG
from preprocess import preprocess_dataset, discover_labeled_wav_paths
from spectrogram import compute_log_mel
from augment import augment_waveform
from model import load_pretrained_model
from smote_embeddings import compute_class_weights


# ── Reproducibility (PyTorch + NumPy + Python RNG) — run before DataLoader/CUDA-heavy work
def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Datasets ─────────────────────────────────────────────────────────────

class EmbeddingDataset(Dataset):
    """Phase 1: each row is one SMOTE 2048-d vector + class index (no spectrogram)."""
    def __init__(self, embeddings_path, labels_path):
        self.X = np.load(embeddings_path)
        self.y = np.load(labels_path)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
        )


class WaveformDataset(Dataset):
    """Phase 2/3: load .npy waveform from CSV, optional augment, then log-mel spec."""
    def __init__(self, csv_path, augment=False, bg_noise_prob=None):
        self.df = pd.read_csv(csv_path)
        self.augment = augment
        self.bg_noise_prob = bg_noise_prob  # Override for Phase 3

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        waveform = np.load(row['filepath'])
        label = int(row['label'])

        if self.augment:
            waveform = augment_waveform(waveform, bg_noise_prob=self.bg_noise_prob)

        spec = compute_log_mel(waveform)
        return (
            torch.tensor(spec, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )


def compute_macro_f1(preds, labels, n_classes=5):
    """Compute macro-averaged F1 score."""
    from sklearn.metrics import f1_score
    return f1_score(labels, preds, average='macro', zero_division=0)


# ── Training Functions ───────────────────────────────────────────────────

def train_phase1(model, device, splits_dir, checkpoints_dir):
    """
    Phase 1 (plain English):
    Teach the small “decision head” on **fake-balanced** fingerprint examples.
    Imagine showing flashcards where every cry type appears equally often, while the
    big visual cortex (CNN body) stays frozen — we only practice the last quiz step.

    Validation still uses **real** spectrograms so we don’t fool ourselves.
    """
    print("\n" + "=" * 60)
    print("PHASE 1: Classification Head Training (SMOTE embeddings)")
    print("=" * 60)

    emb_path = os.path.join(splits_dir, 'train_embeddings_smote.npy')
    labels_path = os.path.join(splits_dir, 'train_labels_smote.npy')

    if not os.path.exists(emb_path):
        print("ERROR: SMOTE embeddings not found. Run smote_embeddings.py first.")
        return model

    # Freeze backbone
    model.freeze_backbone()

    # Datasets
    train_dataset = EmbeddingDataset(emb_path, labels_path)
    val_dataset = WaveformDataset(os.path.join(splits_dir, 'val.csv'), augment=False)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

    # Class weights from REAL training set
    train_df = pd.read_csv(os.path.join(splits_dir, 'train.csv'))
    class_weights = compute_class_weights(train_df)
    weight_tensor = torch.tensor(
        [class_weights[i] for i in range(CONFIG['n_classes'])],
        dtype=torch.float32
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = optim.Adam(
        [p for p in model.head.parameters() if p.requires_grad],
        lr=CONFIG['phase1_lr']
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=CONFIG['lr_reduce_factor'],
        patience=CONFIG['lr_reduce_patience']
    )

    best_val_loss = float('inf')
    patience_counter = 0
    best_path = os.path.join(checkpoints_dir, 'phase1_best.pth')

    for epoch in range(1, CONFIG['phase1_epochs'] + 1):
        # --- Training pass: show batches of fingerprint vectors → predict cry label ---
        total_loss = 0
        for emb_batch, label_batch in train_loader:
            emb_batch = emb_batch.to(device)
            label_batch = label_batch.to(device)

            logits = model.get_logits_from_embedding(emb_batch)
            loss = criterion(logits, label_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # --- Validation pass: full audio→picture→network, to match real deployment ---
        val_loss = 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for spec_batch, label_batch in val_loader:
                spec_batch = spec_batch.to(device)
                label_batch = label_batch.to(device)

                logits = model.get_logits(spec_batch)
                loss = criterion(logits, label_batch)
                val_loss += loss.item()

                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(label_batch.cpu().numpy())

        avg_val_loss = val_loss / max(len(val_loader), 1)
        macro_f1 = compute_macro_f1(all_preds, all_labels)

        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        saved = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_path)
            patience_counter = 0
            saved = " ★ SAVED"
        else:
            patience_counter += 1

        print(f"  Epoch {epoch:2d}/{CONFIG['phase1_epochs']}  "
              f"train_loss={avg_train_loss:.4f}  val_loss={avg_val_loss:.4f}  "
              f"macro_F1={macro_f1:.4f}  lr={current_lr:.1e}{saved}")

        if patience_counter >= CONFIG['phase1_patience']:
            print(f"  Early stopping at epoch {epoch}")
            break

    # Reload best
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    print(f"  Phase 1 complete. Best val loss: {best_val_loss:.4f}")
    return model


def train_phase2(model, device, splits_dir, checkpoints_dir):
    """
    Phase 2 (plain English):
    Unfreeze the **last two** picture-processing blocks of the CNN.
    Now the model can slightly reshape how it “sees” cries, using real Donate clips
    with light random augmentation. Still mostly the international baseline corpus.
    """
    print("\n" + "=" * 60)
    print("PHASE 2: Partial Backbone Unfreeze (real waveforms)")
    print("=" * 60)

    # Load Phase 1 best
    phase1_path = os.path.join(checkpoints_dir, 'phase1_best.pth')
    if os.path.exists(phase1_path):
        model.load_state_dict(torch.load(phase1_path, map_location=device, weights_only=True))
        print("  Loaded Phase 1 checkpoint")

    model.unfreeze_last_n_blocks(2)  # conv5+conv6 typically — see model.get_blocks()

    # Donate splits only in Phase 2
    train_dataset = WaveformDataset(os.path.join(splits_dir, 'train.csv'), augment=True)
    val_dataset = WaveformDataset(os.path.join(splits_dir, 'val.csv'), augment=False)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True,
                              num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False,
                            num_workers=0)

    # Class weights
    train_df = pd.read_csv(os.path.join(splits_dir, 'train.csv'))
    class_weights = compute_class_weights(train_df)
    weight_tensor = torch.tensor(
        [class_weights[i] for i in range(CONFIG['n_classes'])],
        dtype=torch.float32
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = optim.Adam(model.get_trainable_params(), lr=CONFIG['phase2_lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=CONFIG['lr_reduce_factor'],
        patience=CONFIG['lr_reduce_patience']
    )

    best_val_loss = float('inf')
    patience_counter = 0
    best_path = os.path.join(checkpoints_dir, 'phase2_best.pth')

    for epoch in range(1, CONFIG['phase2_epochs'] + 1):
        model.train()
        total_loss = 0
        for spec_batch, label_batch in tqdm(train_loader, desc=f"  Phase 2 Epoch {epoch}",
                                             leave=False):
            spec_batch = spec_batch.to(device)
            label_batch = label_batch.to(device)

            logits = model.get_logits(spec_batch)
            loss = criterion(logits, label_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # Validate
        model.eval()
        val_loss = 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for spec_batch, label_batch in val_loader:
                spec_batch = spec_batch.to(device)
                label_batch = label_batch.to(device)

                logits = model.get_logits(spec_batch)
                loss = criterion(logits, label_batch)
                val_loss += loss.item()

                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(label_batch.cpu().numpy())

        avg_val_loss = val_loss / max(len(val_loader), 1)
        macro_f1 = compute_macro_f1(all_preds, all_labels)

        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        saved = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_path)
            patience_counter = 0
            saved = " ★ SAVED"
        else:
            patience_counter += 1

        print(f"  Epoch {epoch:2d}/{CONFIG['phase2_epochs']}  "
              f"train_loss={avg_train_loss:.4f}  val_loss={avg_val_loss:.4f}  "
              f"macro_F1={macro_f1:.4f}  lr={current_lr:.1e}{saved}")

        if patience_counter >= CONFIG['phase2_patience']:
            print(f"  Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    print(f"  Phase 2 complete. Best val loss: {best_val_loss:.4f}")
    return model


def train_phase3(model, device, splits_dir, checkpoints_dir):
    """
    Phase 3 (plain English):
    Bring the model closer to **Filipino** home recordings.
    We usually mix in a little of the old Donate data (“replay”) so it doesn’t forget
    everything it learned before. Checkpoints track Filipino validation score.
    """
    print("\n" + "=" * 60)
    print("PHASE 3: Filipino Cry Adaptation")
    print("=" * 60)

    filipino_raw_dir = CONFIG['raw_filipino_dir']
    filipino_processed_dir = CONFIG['processed_filipino_dir']

    # Check if Filipino data exists (flat or nested folder layout)
    has_data = len(discover_labeled_wav_paths(filipino_raw_dir)) > 0

    if not has_data:
        print("  ⚠ No Filipino cry data found. Skipping Phase 3.")
        print(f"  Place WAV files in: {filipino_raw_dir}")
        print(f"  Expected subfolders: hungry/ sleepy/ burping/ discomfort/ belly_pain/")
        return model

    # ── Step 1: Preprocess Filipino data if not already done ──────────
    filipino_manifest_path = os.path.join(filipino_processed_dir, 'manifest.csv')
    if not os.path.exists(filipino_manifest_path):
        print("  Preprocessing Filipino cry data...")
        filipino_df = preprocess_dataset(filipino_raw_dir, filipino_processed_dir)
        filipino_df.to_csv(filipino_manifest_path, index=False)
        print(f"  Filipino manifest saved: {filipino_manifest_path}")
    else:
        filipino_df = pd.read_csv(filipino_manifest_path)
        print(f"  Loaded existing Filipino manifest: {len(filipino_df)} samples")

    if len(filipino_df) > 0:
        n_miss = int((~filipino_df['filepath'].apply(lambda p: os.path.isfile(str(p)))).sum())
        if n_miss > 0:
            print(f"  ⚠ {n_miss} Filipino manifest paths missing on disk — re-preprocessing from raw WAVs...")
            filipino_df = preprocess_dataset(filipino_raw_dir, filipino_processed_dir)
            filipino_df.to_csv(filipino_manifest_path, index=False)
            print(f"  Filipino manifest rewritten: {filipino_manifest_path}")
            _fsplits = os.path.join(CONFIG['splits_dir'], 'filipino')
            for split_fn in ('train.csv', 'val.csv', 'test.csv', 'train_phase3.csv'):
                sp = os.path.join(_fsplits, split_fn)
                if os.path.isfile(sp):
                    os.remove(sp)

    if len(filipino_df) == 0:
        print("  ⚠ No Filipino samples passed QC. Skipping Phase 3.")
        return model

    # ── Step 2: Stratified split for Filipino data ────────────────────
    from dataset import create_splits as create_filipino_splits

    filipino_splits_dir = os.path.join(CONFIG['splits_dir'], 'filipino')
    os.makedirs(filipino_splits_dir, exist_ok=True)

    filipino_train_csv = os.path.join(filipino_splits_dir, 'train.csv')
    if not os.path.exists(filipino_train_csv):
        print("  Creating Filipino stratified splits...")
        filipino_splits = create_filipino_splits(filipino_df, filipino_splits_dir)
    else:
        print(f"  Using existing Filipino splits from: {filipino_splits_dir}")

    # ── Step 3: Load Phase 2 checkpoint ───────────────────────────────
    phase2_path = os.path.join(checkpoints_dir, 'phase2_best.pth')
    if os.path.exists(phase2_path):
        model.load_state_dict(torch.load(phase2_path, map_location=device, weights_only=True))
        print("  Loaded Phase 2 checkpoint")

    # ── Step 4: Freeze backbone, unfreeze last 1 block ────────────────
    model.freeze_backbone()
    model.unfreeze_last_n_blocks(1)

    # ── Step 5: Datasets with BG noise probability raised to 0.60 ─────
    filipino_train_df = pd.read_csv(filipino_train_csv)

    train_dataset_fil = WaveformDataset(
        filipino_train_csv, augment=True, bg_noise_prob=float(CONFIG['aug_phase3_bg_noise_prob'])
    )
    val_dataset = WaveformDataset(
        os.path.join(filipino_splits_dir, 'val.csv'), augment=False
    )

    donate_train_csv = os.path.join(splits_dir, 'train.csv')
    replay_r = float(CONFIG.get('phase3_donate_replay_ratio', 0.0))
    use_replay = replay_r > 1e-6 and os.path.isfile(donate_train_csv)
    if replay_r > 1e-6 and not os.path.isfile(donate_train_csv):
        print(
            "  ⚠ phase3_donate_replay_ratio > 0 but donate train.csv missing "
            "— Phase 3 stays Filipino-only"
        )

    gen = torch.Generator().manual_seed(CONFIG['seed'])
    use_balanced = CONFIG.get('phase3_balanced_sampler', True)

    nf = len(train_dataset_fil)
    mult = float(CONFIG.get('phase3_epoch_size_multiplier', 1.0))
    num_draws_raw = max(nf, int(round(nf * max(mult, 1e-9))))
    cap_cfg = CONFIG.get('phase3_max_samples_per_epoch')
    if cap_cfg is None:
        num_samples_epoch = num_draws_raw
    else:
        num_samples_epoch = min(num_draws_raw, int(cap_cfg))
    print(
        f"  Phase 3 epoch length: Filipino train n={nf} → sampler draws {num_samples_epoch} samples/epoch "
        f"(phase3_epoch_size_multiplier={mult})"
    )

    if use_replay:
        donate_train_ds = WaveformDataset(
            donate_train_csv, augment=True, bg_noise_prob=None
        )
        train_dataset = ConcatDataset([train_dataset_fil, donate_train_ds])
        nd = len(donate_train_ds)
        r = min(max(replay_r, 1e-6), 0.9)
        one_minus = 1.0 - r
        if use_balanced:
            counts = filipino_train_df.groupby('label').size()
            fil_w = np.array(
                [1.0 / counts[int(lb)] for lb in filipino_train_df['label']],
                dtype=np.float64,
            )
            fil_w = fil_w / fil_w.sum() * one_minus
        else:
            fil_w = np.full(nf, one_minus / nf, dtype=np.float64)
        don_w = np.full(nd, r / nd, dtype=np.float64)
        w_concat = np.concatenate([fil_w, don_w])
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(w_concat, dtype=torch.double),
            num_samples=num_samples_epoch,
            replacement=True,
            generator=gen,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=CONFIG['batch_size'],
            sampler=sampler,
            num_workers=0,
        )
        print(
            f"  Phase 3: donate replay ratio={r:.2f} "
            f"(Fil train n={nf}, donate train n={nd}; balanced_within_fil={use_balanced})"
        )
    elif use_balanced:
        counts = filipino_train_df.groupby('label').size()
        sample_weights = (
            filipino_train_df['label'].astype(int).map(lambda c: 1.0 / counts[c]).values
        )
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=num_samples_epoch,
            replacement=True,
            generator=gen,
        )
        train_loader = DataLoader(
            train_dataset_fil,
            batch_size=CONFIG['batch_size'],
            sampler=sampler,
            num_workers=0,
        )
        print("  Phase 3: WeightedRandomSampler (minority Filipino classes seen more often)")
    else:
        train_loader = DataLoader(
            train_dataset_fil,
            batch_size=CONFIG['batch_size'],
            shuffle=True,
            num_workers=0,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=0,
    )

    phase3_ck_metric = CONFIG.get('phase3_checkpoint_metric', 'macro_f1')
    use_joint = (
        CONFIG.get('phase3_joint_checkpoint', False)
        and phase3_ck_metric == 'macro_f1'
    )
    donate_val_csv = os.path.join(splits_dir, 'val.csv')
    donate_val_loader = None
    joint_lambda = float(CONFIG.get('phase3_joint_lambda', 0.55))
    if use_joint:
        if os.path.isfile(donate_val_csv):
            donate_val_ds = WaveformDataset(donate_val_csv, augment=False)
            donate_val_loader = DataLoader(
                donate_val_ds,
                batch_size=CONFIG['batch_size'],
                shuffle=False,
                num_workers=0,
            )
            print(
                f"  Phase 3 checkpoint: joint val macro-F1 "
                f"({joint_lambda:.2f}×Fil + {1 - joint_lambda:.2f}×donate)"
            )
        else:
            print("  ⚠ Joint checkpoint disabled — donate val.csv missing")
            use_joint = False

    use_uniform_p3_ce = CONFIG.get(
        'phase3_cross_entropy_uniform_class_weights',
        False,
    )
    if use_uniform_p3_ce:
        criterion = nn.CrossEntropyLoss()
        print(
            '  Phase 3 loss: CrossEntropy uniform (class weight 1 each; sampler balancing unchanged)'
        )
    else:
        class_weights = compute_class_weights(filipino_train_df)
        weight_tensor = torch.tensor(
            [class_weights[i] for i in range(CONFIG['n_classes'])],
            dtype=torch.float32,
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        if use_replay:
            print(
                "  Phase 3 loss: CrossEntropy weighted (Filipino train marginal × CONFIG "
                "loss_class_weight_multipliers; same tensor on replay + Filipino batches)"
            )
        else:
            print(
                "  Phase 3 loss: CrossEntropy weighted "
                "(Filipino train marginal × CONFIG loss_class_weight_multipliers)"
            )

    optimizer = optim.Adam(model.get_trainable_params(), lr=CONFIG['phase3_lr'])
    scheduler_mode = 'max' if phase3_ck_metric == 'macro_f1' else 'min'
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=scheduler_mode, factor=CONFIG['lr_reduce_factor'],
        patience=CONFIG['phase3_lr_reduce_patience']
    )

    if phase3_ck_metric == 'macro_f1':
        best_track = float('-inf')
        best_desc = (
            f'joint val ({joint_lambda:.2f} Fil + {1 - joint_lambda:.2f} donate macro-F1)'
            if use_joint else 'Filipino val macro F1'
        )
    elif phase3_ck_metric == 'val_loss':
        best_track = float('inf')
        best_desc = 'val loss'
    else:
        raise ValueError(
            f"Unknown phase3_checkpoint_metric {phase3_ck_metric!r}; "
            "use 'macro_f1' or 'val_loss'."
        )

    patience_counter = 0
    best_path = os.path.join(checkpoints_dir, 'phase3_best.pth')

    # Filipino val macro-F1 at Phase 2 weights (before any Phase 3 optimizer steps).
    # Phase 3 "Epoch 1" line is after the first training epoch; comparing to this avoids
    # thinking 0.15–0.20 is a bug when it is mostly donate→Filipino cold transfer + macro-F1.
    model.eval()
    base_preds, base_labels = [], []
    with torch.no_grad():
        for spec_batch, label_batch in val_loader:
            spec_batch = spec_batch.to(device)
            label_batch = label_batch.to(device)
            logits = model.get_logits(spec_batch)
            base_preds.extend(logits.argmax(dim=1).cpu().numpy())
            base_labels.extend(label_batch.cpu().numpy())
    base_f1 = compute_macro_f1(base_preds, base_labels)
    print(f"  Filipino val macro-F1 (Phase 2 checkpoint, no Phase 3 training yet): {base_f1:.4f}")

    # ── Step 7: Training loop ─────────────────────────────────────────
    for epoch in range(1, CONFIG['phase3_epochs'] + 1):
        model.train()
        total_loss = 0
        for spec_batch, label_batch in tqdm(train_loader, desc=f"  Phase 3 Epoch {epoch}",
                                             leave=False):
            spec_batch = spec_batch.to(device)
            label_batch = label_batch.to(device)

            logits = model.get_logits(spec_batch)
            loss = criterion(logits, label_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / max(len(train_loader), 1)

        # Validate
        model.eval()
        val_loss = 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for spec_batch, label_batch in val_loader:
                spec_batch = spec_batch.to(device)
                label_batch = label_batch.to(device)

                logits = model.get_logits(spec_batch)
                loss = criterion(logits, label_batch)
                val_loss += loss.item()

                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(label_batch.cpu().numpy())

        avg_val_loss = val_loss / max(len(val_loader), 1)
        macro_f1 = compute_macro_f1(all_preds, all_labels)

        donate_macro_f1 = float('nan')
        if use_joint:
            d_preds, d_labels = [], []
            with torch.no_grad():
                for spec_batch, label_batch in donate_val_loader:
                    spec_batch = spec_batch.to(device)
                    label_batch = label_batch.to(device)
                    logits = model.get_logits(spec_batch)
                    loss = criterion(logits, label_batch)
                    preds = logits.argmax(dim=1).cpu().numpy()
                    d_preds.extend(preds)
                    d_labels.extend(label_batch.cpu().numpy())
            donate_macro_f1 = compute_macro_f1(d_preds, d_labels)
            track_score = (
                joint_lambda * macro_f1 + (1.0 - joint_lambda) * donate_macro_f1
            )
        elif phase3_ck_metric == 'macro_f1':
            track_score = macro_f1
        else:
            track_score = avg_val_loss

        if phase3_ck_metric == 'macro_f1':
            scheduler.step(track_score)
        else:
            scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        saved = ""
        if phase3_ck_metric == 'macro_f1':
            improved = track_score > best_track
        else:
            improved = avg_val_loss < best_track

        if improved:
            best_track = track_score if phase3_ck_metric == 'macro_f1' else avg_val_loss
            torch.save(model.state_dict(), best_path)
            patience_counter = 0
            saved = " ★ SAVED"
        else:
            patience_counter += 1

        if use_joint:
            metrics_tail = (
                f"Fil_macro={macro_f1:.4f}  don_macro={donate_macro_f1:.4f}  "
                f"joint={track_score:.4f}"
            )
        else:
            metrics_tail = f"macro_F1={macro_f1:.4f}"

        print(f"  Epoch {epoch:2d}/{CONFIG['phase3_epochs']}  "
              f"train_loss={avg_train_loss:.4f}  val_loss={avg_val_loss:.4f}  "
              f"{metrics_tail}  lr={current_lr:.1e}{saved}")

        if patience_counter >= CONFIG['phase3_patience']:
            print(f"  Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    print(f"  Phase 3 complete. Best {best_desc}: {best_track:.4f}")
    return model


# ── Main ─────────────────────────────────────────────────────────────────

def run_training(phase='all'):
    """
    Train PhilCry phases.

    ``phase``:
      'all' — run 1 then 2 then 3 (normal full recipe).
      '1', '2', '3' — only that stage (you must already have earlier checkpoints if you skip ahead).

    Device: uses NVIDIA GPU if present; otherwise CPU (slower but works).
    """
    set_seed(CONFIG['seed'])

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    splits_dir = CONFIG['splits_dir']
    checkpoints_dir = CONFIG['checkpoints_dir']
    os.makedirs(checkpoints_dir, exist_ok=True)

    p1 = os.path.join(checkpoints_dir, 'phase1_best.pth')
    p2 = os.path.join(checkpoints_dir, 'phase2_best.pth')

    phase = phase.strip().lower()
    if phase not in ('all', '1', '2', '3'):
        raise ValueError(f"phase must be all|1|2|3; got {phase!r}")

    if phase == '2' and not os.path.isfile(p1):
        print(
            "\n⚠  No phase1_best.pth — Phase 2 will start from pretrained backbone + fresh head.",
        )
        print("   Run Phase 1 first unless you intentionally resume from PANNs weights only.\n")
    if phase == '3' and not os.path.isfile(p2):
        print(
            "\n⚠  No phase2_best.pth — Phase 3 will not load a Phase-2-adjusted backbone.",
        )
        print("   Run Phase 2 (after Phase 1) for normal Filipino adaptation.\n")

    model = load_pretrained_model(device=device)

    if phase in ('all', '1'):
        model = train_phase1(model, device, splits_dir, checkpoints_dir)
    if phase in ('all', '2'):
        model = train_phase2(model, device, splits_dir, checkpoints_dir)
    if phase in ('all', '3'):
        model = train_phase3(model, device, splits_dir, checkpoints_dir)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Checkpoints saved in: {checkpoints_dir}")

    return model


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="PhilCry 3-phase fine-tuning (SMOTE head → waveform partial unfreeze → Filipino)"
    )
    parser.add_argument(
        '--phase',
        choices=('all', '1', '2', '3'),
        default='all',
        help="Run phase 1, 2, 3 individually, or the full pipeline (default: all)",
    )
    args = parser.parse_args()
    run_training(phase=args.phase)
