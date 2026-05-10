"""
PhilCry — Domain & age-group evaluation (CNN14 pipeline).

What this file does
-------------------
Produces **research reports**: baseline vs Philippine domain, optional age strata (from CSV or path
patterns), figures/JSON under ``eval_study`` — it analyzes checkpoints; it does not replace normal
``evaluate.py`` test scoring unless you use overlapping options by hand.

READ THIS IF YOU ARE NOT A PROGRAMMER
-------------------------------------
This script does **not** train the sold product by default. It prints research-style
reports: “how well do we do on Philippine clips vs international clips?” and optional
“how does age bucket change scores?”.

Bundled with the main training pipeline via run_pipeline.py (after train/evaluate).
Does not modify deployment checkpoints under checkpoints/ except optional --finetune copy under eval_study/.
Loads the same architecture/checkpoint as production for analysis.

Age-group breakdown for Filipino data:
  • CSV may include age_months (or age_group).
  • Path bands are three only: 0–3, 4–6, 7–12 mo. Folders named 6–12 or 7–8 are aliases of 7–12.

The baseline / donate corpus typically has no age metadata in paths; domain comparison is
baseline vs Filipino overall, with age strata available only for Filipino.

Age bins use a three-stage scheme (~0–3, ~3–6, ~6–12 months) for descriptive
grouping only; reported metrics still reflect dataset/recording conditions, not
clinical or biological claims.

File layout (this module is long)
---------------------------------
  argparse CLI at bottom  →  loads production checkpoint  →  builds reports/JSON under
  CONFIG['eval_study_dir']. Age-from-path helpers live in age_path_infer.py. Search for
  ``def main`` / ``def run_`` for the major stages.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from age_path_infer import (
    PATH_AGE_BAND_TAG_LABELS,
    infer_age_months_from_filepath,
    infer_path_age_band_tag,
)
from config import CONFIG, LABEL_NAMES
from evaluate import find_best_checkpoint, resolve_production_checkpoint_path
from model import DeepInfantModel
from smote_embeddings import compute_class_weights
from spectrogram import compute_log_mel
from train import WaveformDataset


# Three-stage age scheme (contiguous months in (0, 12]; see months_to_age_group).
AGE_GROUP_ORDER = (
    "early_neonatal_0_3mo",   # ~0–3 mo
    "developing_3_6mo",       # ~3–6 mo
    "later_6_12mo",           # numeric bin (6,12]; path labels describe as 7–12 mo tier
)

STAGE_DESCRIPTIONS = {
    "early_neonatal_0_3mo": (
        "1. Early / neonatal cry stage (~0–3 mo): reflexive, survival-based crying"
    ),
    "developing_3_6mo": (
        "2. Developing control stage (~3–6 mo): increasing vocal modulation"
    ),
    "later_6_12mo": (
        "3. Later infancy stage (~7–12 mo from path tiers; numeric bin (6,12]): more structured vocals"
    ),
}

# Strata smaller than this should not be summarized with macro-F1 (unstable).
MIN_N_FOR_MIXED_CLASS_METRICS = 25
# Order for path-derived band summaries (Finer than AGE_GROUP_ORDER; sparse cells OK).
PATH_AGE_TAG_ORDER = (
    "0_3_mo",
    "4_6_mo",
    "7_12_mo",
)
# Minimum n for reporting age×class recall (single true-class slice).
MIN_N_AGE_CLASS_SLICE = 5


def months_to_age_group(months: float) -> Optional[str]:
    """
    Map age in months to a three-stage bin: (0,3], (3,6], (6,12].
    """
    if months is None or (isinstance(months, float) and np.isnan(months)):
        return None
    m = float(months)
    if m <= 0.0 or m > 12.0:
        return None
    if m <= 3.0:
        return "early_neonatal_0_3mo"
    if m <= 6.0:
        return "developing_3_6mo"
    return "later_6_12mo"


def _ensure_age_group_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add `age_group` from `age_months` if missing."""
    out = df.copy()
    if "age_group" in out.columns and "age_months" not in out.columns:
        return out
    if "age_months" in out.columns:
        out["age_group"] = out["age_months"].apply(months_to_age_group)
    return out


def _infer_age_months_from_paths(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing age_months from filepath patterns (Filipino folder naming)."""
    out = df.copy()
    if "age_months" not in out.columns:
        out["age_months"] = np.nan
    for idx in out.index:
        v = out.at[idx, "age_months"]
        if pd.isna(v):
            m = infer_age_months_from_filepath(str(out.at[idx, "filepath"]))
            if m is not None:
                out.at[idx, "age_months"] = m
    return out


def _load_csv(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    required = {"filepath", "label", "label_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV {path} missing columns: {sorted(missing)}")
    out = _infer_age_months_from_paths(df)
    return _ensure_age_group_column(out)


@dataclass
class PredictionBatch:
    y_true: np.ndarray
    y_pred: np.ndarray
    probs: np.ndarray
    embeddings: np.ndarray
    domain: str


def collect_predictions(
    model: nn.Module,
    df: pd.DataFrame,
    device: str,
    domain: str,
) -> PredictionBatch:
    """Run frozen model on every row; return arrays for metrics and plots."""
    model.eval()
    ys, preds, prob_list, emb_list = [], [], [], []

    with torch.no_grad():
        for _, row in df.iterrows():
            waveform = np.load(row["filepath"])
            spec = compute_log_mel(waveform)
            spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).to(device)
            emb = model.forward_embedding(spec_tensor).cpu().numpy()[0]
            logits = model.get_logits(spec_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = int(probs.argmax())
            ys.append(int(row["label"]))
            preds.append(pred)
            prob_list.append(probs)
            emb_list.append(emb)

    return PredictionBatch(
        y_true=np.array(ys, dtype=np.int64),
        y_pred=np.array(preds, dtype=np.int64),
        probs=np.stack(prob_list, axis=0),
        embeddings=np.stack(emb_list, axis=0),
        domain=domain,
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1_pc, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(CONFIG["n_classes"])),
        zero_division=0,
    )
    cm = confusion_matrix(
        y_true, y_pred, labels=list(range(CONFIG["n_classes"]))
    )
    label_names = [LABEL_NAMES[i] for i in range(CONFIG["n_classes"])]
    pred_distribution = {
        label_names[j]: int(np.sum(y_pred == j)) for j in range(CONFIG["n_classes"])
    }
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class_precision": [float(x) for x in prec],
        "per_class_recall": [float(x) for x in rec],
        "per_class_f1": [float(x) for x in f1_pc],
        "support": [int(x) for x in sup],
        "confusion_matrix": cm.tolist(),
        "predicted_class_counts": pred_distribution,
    }


def prediction_behavior_table(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Normalized prediction patterns (rows = true class, cols = predicted)."""
    cm = confusion_matrix(
        y_true, y_pred, labels=list(range(CONFIG["n_classes"]))
    ).astype(np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    norm = cm / row_sums
    label_names = [LABEL_NAMES[i] for i in range(CONFIG["n_classes"])]
    return {
        "rows_true_class": label_names,
        "columns_predicted": label_names,
        "counts": cm.astype(int).tolist(),
        "row_normalized": norm.round(4).tolist(),
    }


def single_true_class_slice_diagnostic(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """
    Metrics when every row has the *same* true class (e.g. hungry-only slice).
    Macro-F1 across 5 classes is misleading here; report recall for the held true class.
    """
    n = int(len(y_true))
    if n == 0:
        return {"n": 0, "skipped": True, "reason": "empty stratum"}
    t0 = int(y_true[0])
    if not np.all(y_true == t0):
        return {
            "n": n,
            "skipped": True,
            "reason": "internal_error: heterogeneous y_true in single-class slice",
        }
    name = LABEL_NAMES[t0]
    recall_here = float(np.mean(y_pred == t0))
    label_names = [LABEL_NAMES[j] for j in range(CONFIG["n_classes"])]
    pred_counts = {label_names[j]: int(np.sum(y_pred == j)) for j in range(CONFIG["n_classes"])}
    return {
        "n": n,
        "true_class": name,
        "recall_for_true_class": recall_here,
        "predicted_class_counts": pred_counts,
    }


def per_class_slices_from_batch(
    y_true: np.ndarray, y_pred: np.ndarray, min_n: int = MIN_N_AGE_CLASS_SLICE
) -> dict[str, Any]:
    """Diagnostics for each true cry class on the given prediction batch."""
    out: dict[str, Any] = {}
    for k in range(CONFIG["n_classes"]):
        mask = y_true == k
        n = int(mask.sum())
        key = LABEL_NAMES[k]
        if n < min_n:
            out[key] = {
                "n": n,
                "skipped": True,
                "reason": f"n<{min_n} (unstable recall estimate)",
            }
            continue
        out[key] = single_true_class_slice_diagnostic(y_true[mask], y_pred[mask])
    return out


def merge_domain_batches(
    baseline: PredictionBatch,
    filipino: PredictionBatch,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Concatenate for PCA / distribution comparisons."""
    emb = np.vstack([baseline.embeddings, filipino.embeddings])
    tags = [baseline.domain] * len(baseline.y_true) + [filipino.domain] * len(
        filipino.y_true
    )
    return emb, baseline.y_true, filipino.y_true, tags


def embedding_distribution_stats(
    embeddings: np.ndarray, group_ids: np.ndarray
) -> dict[str, Any]:
    """Per-group mean L2 norm and variance of embedding dimensions (dataset shift)."""
    out: dict[str, Any] = {}
    for g in np.unique(group_ids):
        mask = group_ids == g
        sub = embeddings[mask]
        out[str(g)] = {
            "n": int(sub.shape[0]),
            "mean_l2_norm": float(np.linalg.norm(sub.mean(axis=0))),
            "mean_dim_std": float(sub.std(axis=0).mean()),
        }
    return out


def run_pca_scatter(
    embeddings: np.ndarray,
    tags: list[str],
    out_png: str,
    random_state: int = 42,
) -> dict[str, Any]:
    """2D PCA of backbone embeddings colored by domain tag."""
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    pca = PCA(n_components=2, random_state=random_state)
    z = pca.fit_transform(embeddings)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    for tag in sorted(set(tags)):
        m = np.array([t == tag for t in tags])
        ax.scatter(z[m, 0], z[m, 1], s=8, alpha=0.6, label=tag)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Embedding PCA by domain (exploratory)")
    ax.legend(markerscale=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    return {
        "explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
        "output_path": out_png,
    }


def optional_finetune_copy(
    base_state: dict,
    filipino_train_csv: str,
    filipino_val_csv: str,
    device: str,
    out_weights: str,
    epochs: int,
    lr: float,
) -> dict[str, Any]:
    """
    Train a duplicate model instance only; never writes production checkpoints.
    Mirrors Phase-3 style: freeze backbone, unfreeze last block + head.
    """
    dup = DeepInfantModel()
    dup.load_state_dict(copy.deepcopy(base_state))
    dup = dup.to(device)
    dup.freeze_backbone()
    dup.unfreeze_last_n_blocks(1)

    train_ds = WaveformDataset(
        filipino_train_csv,
        augment=True,
        bg_noise_prob=float(CONFIG["aug_phase3_bg_noise_prob"]),
    )
    val_ds = WaveformDataset(filipino_val_csv, augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0
    )

    train_df = pd.read_csv(filipino_train_csv)
    cw = compute_class_weights(train_df)
    w = torch.tensor([cw[i] for i in range(CONFIG["n_classes"])], dtype=torch.float32).to(
        device
    )
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = optim.Adam(dup.get_trainable_params(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=CONFIG["lr_reduce_factor"],
        patience=CONFIG["phase3_lr_reduce_patience"],
    )

    best_val = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        dup.train()
        total = 0.0
        for spec_b, lab_b in tqdm(
            train_loader, desc=f"Finetune copy epoch {epoch}", leave=False
        ):
            spec_b = spec_b.to(device)
            lab_b = lab_b.to(device)
            logits = dup.get_logits(spec_b)
            loss = criterion(logits, lab_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        avg_tr = total / max(len(train_loader), 1)

        dup.eval()
        vloss = 0.0
        preds, labs = [], []
        with torch.no_grad():
            for spec_b, lab_b in val_loader:
                spec_b = spec_b.to(device)
                lab_b = lab_b.to(device)
                logits = dup.get_logits(spec_b)
                vloss += criterion(logits, lab_b).item()
                preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                labs.extend(lab_b.cpu().numpy().tolist())
        avg_va = vloss / max(len(val_loader), 1)
        macro_f1 = f1_score(labs, preds, average="macro", zero_division=0)
        scheduler.step(avg_va)
        history.append(
            {"epoch": float(epoch), "train_loss": avg_tr, "val_loss": avg_va, "val_macro_f1": macro_f1}
        )
        if avg_va < best_val:
            best_val = avg_va
            os.makedirs(os.path.dirname(out_weights) or ".", exist_ok=True)
            torch.save(dup.state_dict(), out_weights)

    return {"best_val_loss": best_val, "saved_path": out_weights, "history": history}


def run_study(
    baseline_csv: str,
    filipino_csv: str,
    device: str,
    out_dir: str,
    checkpoint_path: Optional[str],
    finetune: bool,
    finetune_epochs: int,
    finetune_lr: float,
    filipino_train_csv: Optional[str],
    filipino_val_csv: Optional[str],
) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)

    base = _load_csv(baseline_csv)
    fil = _load_csv(filipino_csv)

    if checkpoint_path is None:
        prod_path = resolve_production_checkpoint_path(CONFIG["checkpoints_dir"])
        if prod_path:
            checkpoint_path = prod_path

    if checkpoint_path and os.path.isfile(checkpoint_path):
        model = DeepInfantModel()
        model.load_state_dict(
            torch.load(checkpoint_path, map_location=device, weights_only=True)
        )
        model = model.to(device)
        ck_used = checkpoint_path
    else:
        model = find_best_checkpoint(CONFIG["checkpoints_dir"], CONFIG["splits_dir"], device)
        ck_used = "best_from_checkpoints_dir"
        if model is None:
            raise RuntimeError("No checkpoint found; pass --checkpoint or train the model.")

    base_pb = collect_predictions(model, base, device, domain="baseline")
    fil_pb = collect_predictions(model, fil, device, domain="filipino")

    fil_pre_df = pd.read_csv(filipino_csv)
    pre_age_count = (
        int(fil_pre_df["age_months"].notna().sum())
        if "age_months" in fil_pre_df.columns
        else 0
    )
    post_age_count = int(fil["age_months"].notna().sum())

    report: dict[str, Any] = {
        "checkpoint": ck_used,
        "baseline_csv": os.path.abspath(baseline_csv),
        "filipino_csv": os.path.abspath(filipino_csv),
        "age_group_framework": STAGE_DESCRIPTIONS,
        "age_inference_summary": {
            "rows_with_age_months_before_path_heuristic": pre_age_count,
            "rows_with_age_months_after_path_heuristic": post_age_count,
            "rows_filled_by_filepath_heuristic": max(0, post_age_count - pre_age_count),
            "caveat": (
                "Path-based age is a weak proxy: typos, mis-filed clips, or chunk names can "
                "mis-label a stratum. Treat borderline cells as descriptive, not ground truth."
            ),
        },
        "baseline_metrics": compute_metrics(base_pb.y_true, base_pb.y_pred),
        "filipino_metrics": compute_metrics(fil_pb.y_true, fil_pb.y_pred),
        "baseline_behavior": prediction_behavior_table(base_pb.y_true, base_pb.y_pred),
        "filipino_behavior": prediction_behavior_table(fil_pb.y_true, fil_pb.y_pred),
        "baseline_per_class_diagnostics": per_class_slices_from_batch(
            base_pb.y_true, base_pb.y_pred
        ),
        "filipino_per_class_diagnostics": per_class_slices_from_batch(
            fil_pb.y_true, fil_pb.y_pred
        ),
    }

    emb_cat, _, _, tags = merge_domain_batches(base_pb, fil_pb)
    gid = np.array([0] * len(base_pb.y_true) + [1] * len(fil_pb.y_true))
    report["embedding_scalar_stats_by_domain_index"] = embedding_distribution_stats(
        emb_cat, gid
    )
    report["embedding_scalar_stats_by_domain_name"] = embedding_distribution_stats(
        emb_cat, np.array(tags)
    )

    pca_path = os.path.join(out_dir, "figures", "embedding_pca_domains.png")
    report["pca"] = run_pca_scatter(emb_cat, tags, pca_path)

    ag_col = fil["age_group"].to_numpy()
    cls_col = fil["label_name"].to_numpy()
    yt_all = fil_pb.y_true
    yp_all = fil_pb.y_pred

    fil["path_age_band_tag"] = fil["filepath"].astype(str).apply(infer_path_age_band_tag)

    fc = pd.crosstab(
        fil["label_name"],
        fil["age_group"].fillna("missing_age"),
    )
    report["filipino_classes_by_age_group_counts"] = {
        "row_labels": fc.index.tolist(),
        "column_labels": [str(c) for c in fc.columns],
        "counts": fc.fillna(0).astype(int).values.tolist(),
    }

    fc_path = pd.crosstab(
        fil["label_name"],
        fil["path_age_band_tag"].fillna("missing_path_age_tag"),
        margins=False,
    )
    raw_pt = fil["path_age_band_tag"].dropna().unique().tolist()

    def _tag_sort_key(t: str) -> tuple:
        if t in PATH_AGE_TAG_ORDER:
            return (0, PATH_AGE_TAG_ORDER.index(t))
        return (1, str(t))

    present_path_tags = sorted(raw_pt, key=_tag_sort_key)

    tag_counts_series = fil["path_age_band_tag"].value_counts(dropna=False)
    report["filipino_path_age_band_tag_labels"] = dict(PATH_AGE_BAND_TAG_LABELS)
    report["filipino_path_age_band_tag_counts"] = {
        ("missing_path_age_tag" if pd.isna(k) else str(k)): int(v)
        for k, v in tag_counts_series.items()
    }
    report["filipino_classes_by_path_age_band_tag_counts"] = {
        "row_labels": fc_path.index.tolist(),
        "column_labels": [str(c) for c in fc_path.columns],
        "counts": fc_path.fillna(0).astype(int).values.tolist(),
        "_note": (
            "Zeros in the grid are OK: age×cry-class comparisons use only strata with clips "
            "(see *_by_class_diagnostics and path-band metrics)."
        ),
    }

    pt_col = fil["path_age_band_tag"].to_numpy()
    path_tag_metrics: dict[str, Any] = {}
    path_tag_behaviors: dict[str, Any] = {}
    path_tag_class_diag: dict[str, Any] = {str(t): {} for t in present_path_tags}

    if present_path_tags:
        for pt in present_path_tags:
            mask_pt = pt_col == pt
            n_pt = int(mask_pt.sum())
            if n_pt == 0:
                path_tag_metrics[str(pt)] = {"n": 0, "skipped": True}
                path_tag_behaviors[str(pt)] = {"_note": "no rows"}
                continue
            yt_p = yt_all[mask_pt]
            yp_p = yp_all[mask_pt]
            key = str(pt)
            if n_pt < MIN_N_FOR_MIXED_CLASS_METRICS:
                path_tag_metrics[key] = {
                    "n": n_pt,
                    "skipped_full_metrics": True,
                    "reason": (
                        f"n<{MIN_N_FOR_MIXED_CLASS_METRICS}: macro-F1 / multi-class stats "
                        "omitted as unstable for this path band."
                    ),
                    "per_class_within_path_band": per_class_slices_from_batch(yt_p, yp_p),
                }
            else:
                path_tag_metrics[key] = compute_metrics(yt_p, yp_p)
                path_tag_metrics[key]["n"] = n_pt
            path_tag_behaviors[key] = prediction_behavior_table(yt_p, yp_p)

            for cls_name in sorted(pd.unique(cls_col[mask_pt])):
                mask_cell = mask_pt & (cls_col == cls_name)
                n_cell = int(mask_cell.sum())
                if n_cell < MIN_N_AGE_CLASS_SLICE:
                    path_tag_class_diag[key][str(cls_name)] = {
                        "n": n_cell,
                        "skipped": True,
                        "reason": f"n<{MIN_N_AGE_CLASS_SLICE}",
                    }
                    continue
                path_tag_class_diag[key][str(cls_name)] = single_true_class_slice_diagnostic(
                    yt_all[mask_cell], yp_all[mask_cell]
                )
    else:
        path_tag_metrics["_note"] = (
            "No filepath segments matched the three path bands (0–3, 4–6, 7–12 mo aliases)."
        )

    report["filipino_path_age_band_metrics"] = path_tag_metrics
    report["filipino_path_age_band_behavior"] = path_tag_behaviors
    report["filipino_path_age_band_by_class_diagnostics"] = path_tag_class_diag

    has_age = bool(fil["age_group"].notna().any())
    if has_age:
        age_metrics: dict[str, Any] = {}
        age_behaviors: dict[str, Any] = {}
        age_class_diag: dict[str, Any] = {ag: {} for ag in AGE_GROUP_ORDER}
        for ag in AGE_GROUP_ORDER:
            mask_age = ag_col == ag
            n_age = int(mask_age.sum())
            if n_age == 0:
                age_metrics[ag] = {"n": 0, "skipped": True}
                age_behaviors[ag] = {"_note": "no rows"}
                continue
            yt_a = yt_all[mask_age]
            yp_a = yp_all[mask_age]
            if n_age < MIN_N_FOR_MIXED_CLASS_METRICS:
                age_metrics[ag] = {
                    "n": n_age,
                    "skipped_full_metrics": True,
                    "reason": (
                        f"n<{MIN_N_FOR_MIXED_CLASS_METRICS}: macro-F1 / multi-class stats "
                        "omitted as unstable for this age slice."
                    ),
                    "per_class_within_age": per_class_slices_from_batch(yt_a, yp_a),
                }
            else:
                age_metrics[ag] = compute_metrics(yt_a, yp_a)
                age_metrics[ag]["n"] = n_age
            age_behaviors[ag] = prediction_behavior_table(yt_a, yp_a)

            for cls_name in sorted(pd.unique(cls_col[mask_age])):
                mask_cell = mask_age & (cls_col == cls_name)
                n_cell = int(mask_cell.sum())
                if n_cell < MIN_N_AGE_CLASS_SLICE:
                    age_class_diag[ag][str(cls_name)] = {
                        "n": n_cell,
                        "skipped": True,
                        "reason": f"n<{MIN_N_AGE_CLASS_SLICE}",
                    }
                    continue
                age_class_diag[ag][str(cls_name)] = single_true_class_slice_diagnostic(
                    yt_all[mask_cell], yp_all[mask_cell]
                )

        report["filipino_age_group_metrics"] = age_metrics
        report["filipino_age_group_behavior"] = age_behaviors
        report["filipino_age_by_class_diagnostics"] = age_class_diag
    else:
        report["filipino_age_group_metrics"] = {
            "_note": "No usable age_months/age_group in Filipino CSV; age-group analysis skipped."
        }
        report["filipino_age_by_class_diagnostics"] = {}

    report["critical_methodology"] = {
        "baseline_has_no_age": True,
        "comparison_scope": (
            "Baseline vs Filipino comparisons pool ages on the public side; Filipino age strata "
            "are only comparable *within* Filipino. Do not interpret higher Filipino recall in one "
            "age band as 'development' without controlling class mix, recording chain, and n."
        ),
        "slices_100_percent_one_true_class": (
            "filipino_age_by_class_diagnostics and *_per_class_diagnostics report **recall_for_true_class** "
            "(fraction of clips of that cry type the model labels correctly). This is not macro-F1."
        ),
        "minimum_n_mixed_age_slice": MIN_N_FOR_MIXED_CLASS_METRICS,
        "minimum_n_age_class_cell": MIN_N_AGE_CLASS_SLICE,
        "path_age_bands_sparse_grid": (
            "filipino_path_age_band_* uses exactly three path tiers: 0–3, 4–6, 7–12 mo. "
            "Folders named 6–12 or 7–8 are counted in the 7–12 tier. Empty cry-class×age cells "
            "are expected; diagnostics use only strata with clips (see minimum n in this block)."
        ),
        "multiple_testing": (
            "Acoustic pipeline runs separate Mann–Whitney families (global, per-class, per-class-age). "
            "Correcting one family does not control false-discovery rate across *all* thesis tables jointly."
        ),
    }

    report["interpretation_note"] = (
        "Reported gaps may reflect labeling noise, class imbalance, microphone/room differences, and "
        "dataset shift — not language acquisition or clinical risk. Path-inferred age is heuristic."
    )

    json_path = os.path.join(out_dir, "domain_age_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if finetune:
        if not filipino_train_csv or not filipino_val_csv:
            raise ValueError(
                "--finetune requires --filipino_train_csv and --filipino_val_csv "
                "(e.g. data/splits/filipino/train.csv and val.csv)."
            )
        out_ft = os.path.join(out_dir, "finetune_experiment_copy.pth")
        base_state = copy.deepcopy(model.state_dict())
        ft_summary = optional_finetune_copy(
            base_state,
            filipino_train_csv,
            filipino_val_csv,
            device,
            out_ft,
            epochs=finetune_epochs,
            lr=finetune_lr,
        )
        report["optional_finetune_copy"] = ft_summary

        dup = DeepInfantModel()
        dup.load_state_dict(torch.load(out_ft, map_location=device, weights_only=True))
        dup = dup.to(device)
        fil_pb_ft = collect_predictions(dup, fil, device, domain="filipino_finetuned_copy")
        report["filipino_metrics_after_finetune_copy"] = compute_metrics(
            fil_pb_ft.y_true, fil_pb_ft.y_pred
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def _default_baseline_csv() -> str:
    p = os.path.join(CONFIG["splits_dir"], "test.csv")
    if os.path.isfile(p):
        return p
    return os.path.join(CONFIG["processed_donate_dir"], "manifest.csv")


def _default_filipino_csv() -> str:
    return os.path.join(CONFIG["processed_filipino_dir"], "manifest.csv")


def main():
    parser = argparse.ArgumentParser(
        description="Domain & age-group evaluation (same checkpoints as production; outputs under eval_study/)."
    )
    parser.add_argument(
        "--baseline_csv",
        default=None,
        help="CSV with filepath,label,label_name (donate / AudioSet-derived processed).",
    )
    parser.add_argument(
        "--filipino_csv",
        default=None,
        help="Filipino corpus CSV; add age_months for age-group analysis.",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional specific .pth file.")
    parser.add_argument(
        "--out_dir",
        default=CONFIG["eval_study_dir"],
        help="Output directory for JSON and figures.",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Optional: train a duplicated model copy; saves only under out_dir.",
    )
    parser.add_argument("--finetune_epochs", type=int, default=8)
    parser.add_argument("--finetune_lr", type=float, default=1e-5)
    parser.add_argument(
        "--filipino_train_csv",
        default=None,
        help="Required if --finetune (e.g. data/splits/filipino/train.csv).",
    )
    parser.add_argument(
        "--filipino_val_csv",
        default=None,
        help="Required if --finetune (e.g. data/splits/filipino/val.csv).",
    )
    args = parser.parse_args()

    baseline_csv = args.baseline_csv or _default_baseline_csv()
    filipino_csv = args.filipino_csv or _default_filipino_csv()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Baseline CSV:   {baseline_csv}")
    print(f"Filipino CSV:   {filipino_csv}")
    print(f"Output dir:     {args.out_dir}")

    report = run_study(
        baseline_csv=baseline_csv,
        filipino_csv=filipino_csv,
        device=device,
        out_dir=args.out_dir,
        checkpoint_path=args.checkpoint,
        finetune=args.finetune,
        finetune_epochs=args.finetune_epochs,
        finetune_lr=args.finetune_lr,
        filipino_train_csv=args.filipino_train_csv,
        filipino_val_csv=args.filipino_val_csv,
    )

    print("\nSummary (domain comparison):")
    print(
        "  Baseline accuracy:",
        report["baseline_metrics"]["accuracy"],
        " macro_f1:",
        report["baseline_metrics"]["macro_f1"],
    )
    print(
        "  Filipino accuracy:",
        report["filipino_metrics"]["accuracy"],
        " macro_f1:",
        report["filipino_metrics"]["macro_f1"],
    )
    print(f"  Full report: {os.path.join(args.out_dir, 'domain_age_report.json')}")


if __name__ == "__main__":
    main()
