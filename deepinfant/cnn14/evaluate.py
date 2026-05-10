"""
PhilCry — Model Evaluation (V2)
Evaluates checkpoint(s) on held-out TEST CSVs under data/splits.

What this file does
-------------------
Loads a trained checkpoint and **scores** it on chosen split CSVs (Donate / Filipino / both),
printing metrics and optional confusion-matrix images — the usual “how good is this model?” script.

Plain English
-------------
After training we open the “final exam” spreadsheet (test.csv) and ask the model to guess
each cry. We count how often it is right, show a confusion matrix picture, and can compare
different saved checkpoints (e.g. before vs after Filipino tuning).

Default: compare Phase 2 vs Phase 3 on Donate ``val.csv``, load the Donate-val winner,
then score Donate ``test.csv`` (legacy behaviour).

What happens internally
-----------------------
  For each row in a split CSV: load .npy waveform  →  compute_log_mel  →  forward model
  →  argmax or prob vector. Aggregates sklearn metrics + optional confusion-matrix PNG.

CLI:
  python evaluate.py
  python evaluate.py --test-suite filipino [--checkpoint phase3]
  python evaluate.py --test-suite both --checkpoint phase3

Cross-domain matrix (same tests; Phase 2 vs Phase 3, Donate / Filipino / mixed):
  python cross_eval_compare.py

Saved reports (open anytime)
----------------------------
After a run, metrics are also written under **`export/evaluation_reports/`** (next to ONNX):

  • ``last_evaluation.md`` — human-readable summary (Macro / Weighted F1, accuracy, per-class table)
  • ``last_evaluation.json`` — same numbers in machine-readable form

Older runs are kept as ``evaluation_YYYYMMDD_HHMMSS.*`` copies of those files.
"""

import json
import os
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score, precision_recall_fscore_support,
    accuracy_score, confusion_matrix,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG, LABEL_NAMES
from spectrogram import compute_log_mel
from model import DeepInfantModel


def _evaluation_reports_dir() -> str:
    """Directory for Markdown + JSON evaluation summaries (under export/)."""
    d = os.path.join(CONFIG["export_dir"], "evaluation_reports")
    os.makedirs(d, exist_ok=True)
    return d


def _numpy_to_jsonable(obj):
    """Turn sklearn/numpy scalars and arrays into plain Python for JSON."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    return obj


def _result_for_json(result: dict) -> dict:
    """Copy evaluation return dict with arrays converted to lists."""
    out = {}
    for key, val in result.items():
        if key == "class_distribution" and isinstance(val, dict):
            out[key] = {str(k): int(v) for k, v in val.items()}
        elif hasattr(val, "tolist"):
            out[key] = val.tolist()
        else:
            out[key] = _numpy_to_jsonable(val) if isinstance(val, (np.ndarray, np.floating, np.integer)) else val
    return out


def write_last_evaluation_files(
    *,
    runs: list[dict],
    checkpoint_mode: str,
    device: str,
) -> tuple[str, str]:
    """
    Write ``last_evaluation.md`` + ``last_evaluation.json`` plus a timestamped copy.

    Each item in ``runs`` is the dict returned by ``evaluate_model`` (must include
    ``suite_name``, ``csv_path``, ``confusion_matrix_image``, etc.).
    """
    reports_dir = _evaluation_reports_dir()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    payload = {
        "generated_utc": now_iso,
        "checkpoint": checkpoint_mode,
        "device": device,
        "runs": [_result_for_json(r) for r in runs],
    }

    json_path = os.path.join(reports_dir, "last_evaluation.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Markdown: easy to read in Cursor / any editor
    lines = [
        "# PhilCry — evaluation report",
        "",
        f"**Generated:** {now_iso}  ",
        f"**Checkpoint:** `{checkpoint_mode}`  ",
        f"**Device:** `{device}`  ",
        "",
        "---",
        "",
    ]
    for r in runs:
        name = r.get("suite_name", "Test suite")
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"- **CSV:** `{r.get('csv_path', '')}`")
        lines.append(f"- **Samples:** {r.get('n_samples', '')}")
        lines.append(f"- **Macro F1 (primary):** {float(r['macro_f1']):.4f}")
        lines.append(f"- **Weighted F1:** {float(r['weighted_f1']):.4f}")
        lines.append(f"- **Accuracy:** {float(r['accuracy']):.4f}")
        thr = CONFIG.get("deploy_f1_threshold")
        met = r.get("threshold_met")
        if thr is not None and met is not None:
            lines.append(f"- **Deploy threshold (macro F1 ≥ {thr}):** {'yes' if met else 'no'}")
        cm_img = r.get("confusion_matrix_image")
        if cm_img:
            rel = os.path.relpath(cm_img, reports_dir).replace(os.sep, "/")
            lines.append(f"- **Confusion matrix image:** [`{rel}`]({rel})")
        lines.append("")
        labels = r.get("label_names") or []
        prec = np.asarray(r["precision"])
        rec = np.asarray(r["recall"])
        f1c = np.asarray(r["f1_per_class"])
        sup = np.asarray(r["support"], dtype=int)
        lines.append("| Class | Precision | Recall | F1 | Support |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for i, lab in enumerate(labels):
            lines.append(
                f"| {lab} | {prec[i]:.4f} | {rec[i]:.4f} | {f1c[i]:.4f} | {int(sup[i])} |"
            )
        lines.append("")
        lines.append("---")
        lines.append("")

    md_path = os.path.join(reports_dir, "last_evaluation.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Timestamped archive copy
    arch_json = os.path.join(reports_dir, f"evaluation_{stamp}.json")
    arch_md = os.path.join(reports_dir, f"evaluation_{stamp}.md")
    with open(arch_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(arch_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return md_path, json_path


def _compute_val_macro_f1(model, val_csv, device='cpu'):
    """Compute macro F1 on validation set for checkpoint comparison."""
    val_df = pd.read_csv(val_csv)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for _, row in val_df.iterrows():
            waveform = np.load(row['filepath'])
            spec = compute_log_mel(waveform)
            spec_tensor = torch.tensor(spec).float().unsqueeze(0).to(device)
            probs = model(spec_tensor).cpu().numpy()[0]
            all_preds.append(int(probs.argmax()))
            all_labels.append(int(row['label']))

    return f1_score(all_labels, all_preds, average='macro', zero_division=0)


def score_test_csv(model, test_csv: str, device: str = 'cpu') -> dict:
    """
    Run inference on rows of test_csv (filepath, label, …).
    Returns metrics (no plots, no stdout).
    """
    test_df = pd.read_csv(test_csv)
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for _, row in test_df.iterrows():
            waveform = np.load(row['filepath'])
            spec = compute_log_mel(waveform)

            spec_tensor = torch.tensor(spec).float().unsqueeze(0).to(device)
            probs = model(spec_tensor).cpu().numpy()[0]

            pred = int(probs.argmax())
            all_preds.append(pred)
            all_labels.append(int(row['label']))

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    accuracy = accuracy_score(all_labels, all_preds)

    label_names = [LABEL_NAMES[i] for i in range(CONFIG['n_classes'])]
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        all_labels, all_preds,
        labels=list(range(CONFIG['n_classes'])),
        zero_division=0
    )

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(CONFIG['n_classes'])))
    return {
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_per_class': f1_per_class,
        'support': support,
        'confusion_matrix': cm,
        'label_names': label_names,
        'n_samples': len(test_df),
        'csv_path': test_csv,
        'groupby_label_name_counts': dict(test_df.groupby('label_name').size().items()),
    }


def evaluate_model(
    model,
    test_csv,
    device='cpu',
    *,
    suite_name: str = '',
    cm_filename: str = 'confusion_matrix.png',
    silent: bool = False,
):
    """
    Evaluate model on test set (full printed report + optional confusion-matrix PNG).

    silent=True: skip prints/plots/threshold boilerplate; same return keys plus
    ``threshold_met`` for programmatic use (e.g. cross_eval_compare).
    """
    m = score_test_csv(model, test_csv, device)
    test_csv_resolved = m['csv_path']
    macro_f1 = m['macro_f1']
    weighted_f1 = m['weighted_f1']
    accuracy = m['accuracy']
    precision = m['precision']
    recall = m['recall']
    f1_per_class = m['f1_per_class']
    support = m['support']
    cm = m['confusion_matrix']
    label_names = m['label_names']

    threshold = CONFIG['deploy_f1_threshold']
    threshold_met = macro_f1 >= threshold

    if silent:
        return {
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_per_class': f1_per_class,
            'confusion_matrix': cm,
            'threshold_met': threshold_met,
        }

    suite_header = suite_name.strip() if suite_name else os.path.basename(test_csv_resolved)
    print(f"  CSV: {test_csv_resolved}")
    print(f"  Test set: {m['n_samples']} samples")
    print(f"  Class distribution:")
    for label_name, count in sorted(m['groupby_label_name_counts'].items()):
        print(f"    {label_name}: {count}")

    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS — {suite_header.upper()}")
    print("(HELD-OUT TEST SPLIT — NOT VALIDATION)")
    print("=" * 60)
    print(f"\n  ● Macro F1 (PRIMARY):  {macro_f1:.4f}")
    print(f"  ● Weighted F1:         {weighted_f1:.4f}")
    print(f"  ● Overall Accuracy:    {accuracy:.4f}")

    print(f"\n  Per-class metrics:")
    print(f"  {'Class':<14} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*54}")
    for i in range(CONFIG['n_classes']):
        print(f"  {label_names[i]:<14} {precision[i]:>10.4f} {recall[i]:>10.4f} "
              f"{f1_per_class[i]:>10.4f} {int(support[i]):>10d}")

    # ── Confusion Matrix ─────────────────────────────────────────────
    print(f"\n  Confusion Matrix:")
    print(f"  {'':>14}", end="")
    for name in label_names:
        print(f" {name[:8]:>8}", end="")
    print()
    for i, name in enumerate(label_names):
        print(f"  {name:<14}", end="")
        for j in range(CONFIG['n_classes']):
            print(f" {cm[i][j]:>8d}", end="")
        print()

    # Save confusion matrix plot
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.set_title('PhilCry — Confusion Matrix', fontsize=14, fontweight='bold')
    fig.colorbar(im)
    ax.set_xticks(range(CONFIG['n_classes']))
    ax.set_yticks(range(CONFIG['n_classes']))
    ax.set_xticklabels(label_names, rotation=45, ha='right')
    ax.set_yticklabels(label_names)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')

    for i in range(CONFIG['n_classes']):
        for j in range(CONFIG['n_classes']):
            ax.text(j, i, str(cm[i, j]),
                    ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')

    plt.tight_layout()
    cm_path = os.path.join(CONFIG['export_dir'], cm_filename)
    os.makedirs(os.path.dirname(cm_path), exist_ok=True)
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"\n  Confusion matrix saved: {cm_path}")

    # ── Threshold Decision ───────────────────────────────────────────
    print(f"\n  {'=' * 50}")
    if macro_f1 >= threshold:
        print(f"  ✓ DEPLOYMENT THRESHOLD MET (macro F1 {macro_f1:.4f} ≥ {threshold})")
        print(f"  → Proceed to ONNX export")
    else:
        print(f"  ✗ THRESHOLD NOT MET (macro F1 {macro_f1:.4f} < {threshold})")
        print(f"  Suggestions:")
        print(f"    - Collect more Filipino cry data")
        print(f"    - Increase augmentation probabilities")
        print(f"    - Review class weights and training hyperparameters")
        print(f"    - Check for data quality issues in minority classes")
    print(f"  {'=' * 50}")

    return {
        'suite_name': suite_header,
        'csv_path': test_csv_resolved,
        'n_samples': m['n_samples'],
        'label_names': label_names,
        'class_distribution': m['groupby_label_name_counts'],
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_per_class': f1_per_class,
        'support': support,
        'confusion_matrix': cm,
        'confusion_matrix_image': cm_path,
        'threshold_met': threshold_met,
    }


def find_best_checkpoint(checkpoints_dir, splits_dir, device='cpu'):
    """
    Find best checkpoint by comparing Phase 2 and Phase 3 val macro F1.
    Per V2 spec: compare phase2 and phase3 macro F1 on val set, use the better one.
    Falls back to whichever phase is available.
    """
    phase3_path = os.path.join(checkpoints_dir, 'phase3_best.pth')
    phase2_path = os.path.join(checkpoints_dir, 'phase2_best.pth')
    phase1_path = os.path.join(checkpoints_dir, 'phase1_best.pth')

    val_csv = os.path.join(splits_dir, 'val.csv')

    # If both phase2 and phase3 exist, compare their val macro F1
    if os.path.exists(phase2_path) and os.path.exists(phase3_path) and os.path.exists(val_csv):
        val_df = pd.read_csv(val_csv)
        print(
            "  Both Phase 2 and Phase 3 checkpoints found. Comparing macro-F1 on "
            f"DONATE VALIDATION only ({val_csv}; n={len(val_df)}) — used only to pick P2 vs P3."
        )

        # Evaluate Phase 2
        model_p2 = DeepInfantModel()
        model_p2.load_state_dict(torch.load(phase2_path, map_location=device, weights_only=True))
        model_p2 = model_p2.to(device)
        f1_p2 = _compute_val_macro_f1(model_p2, val_csv, device)
        print(f"    Phase 2 val macro F1: {f1_p2:.4f}")

        # Evaluate Phase 3
        model_p3 = DeepInfantModel()
        model_p3.load_state_dict(torch.load(phase3_path, map_location=device, weights_only=True))
        model_p3 = model_p3.to(device)
        f1_p3 = _compute_val_macro_f1(model_p3, val_csv, device)
        print(f"    Phase 3 val macro F1: {f1_p3:.4f}")

        if f1_p3 >= f1_p2:
            print(
                f"  → Loading Phase 3 for TEST evaluation "
                f"(val macro-F1 {f1_p3:.4f} >= {f1_p2:.4f}); "
                "headline Macro-F1 below is on TEST, not VAL."
            )
            return model_p3
        else:
            print(
                f"  → Loading Phase 2 for TEST evaluation "
                f"(val macro-F1 {f1_p2:.4f} > {f1_p3:.4f}); "
                "headline Macro-F1 below is on TEST, not VAL."
            )
            return model_p2

    # Otherwise, use the latest available phase
    best_path = None
    if os.path.exists(phase3_path):
        best_path = phase3_path
        print(f"  Using Phase 3 checkpoint: {phase3_path}")
    elif os.path.exists(phase2_path):
        best_path = phase2_path
        print(f"  Using Phase 2 checkpoint: {phase2_path}")
    elif os.path.exists(phase1_path):
        best_path = phase1_path
        print(f"  Using Phase 1 checkpoint: {phase1_path}")
    else:
        print("ERROR: No checkpoints found!")
        return None

    model = DeepInfantModel()
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model = model.to(device)
    return model


def resolve_production_checkpoint_path(checkpoints_dir: str) -> str | None:
    """
    Filesystem path for weights shipped via export.py (Pi ONNX).

    CONFIG['export_checkpoint_policy']:
      - 'filipino_phase3': phase3_best.pth if present, else phase2, phase1.
      - 'best_donate_val_f1': None — caller should use find_best_checkpoint().
    """
    policy = CONFIG.get('export_checkpoint_policy', 'filipino_phase3')
    phase3_path = os.path.join(checkpoints_dir, 'phase3_best.pth')
    phase2_path = os.path.join(checkpoints_dir, 'phase2_best.pth')
    phase1_path = os.path.join(checkpoints_dir, 'phase1_best.pth')

    if policy == 'best_donate_val_f1':
        return None
    if policy != 'filipino_phase3':
        raise ValueError(
            f"Unknown export_checkpoint_policy {policy!r}; "
            "use 'filipino_phase3' or 'best_donate_val_f1'."
        )
    for path in (phase3_path, phase2_path, phase1_path):
        if os.path.isfile(path):
            return path
    return None


def load_model_from_checkpoint_path(checkpoint_path: str, device: str = 'cpu'):
    """Load DeepInfantModel from a single .pth path."""
    model = DeepInfantModel()
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    return model.to(device)


def load_model_for_eval(
    checkpoints_dir: str,
    splits_dir: str,
    device: str,
    checkpoint: str,
):
    """
    checkpoint: 'auto' (Donate-val winner), 'phase2', or 'phase3'.
    """
    mode = checkpoint.lower().strip().replace('_', '').replace('.', '')
    if mode in ('phase2', '2', 'p2'):
        phase2_path = os.path.join(checkpoints_dir, 'phase2_best.pth')
        if not os.path.isfile(phase2_path):
            print(f"ERROR: {phase2_path} not found")
            return None
        print(f"  Checkpoint: Phase 2 (forced) — {phase2_path}")
        return load_model_from_checkpoint_path(phase2_path, device)
    if mode in ('phase3', '3', 'p3'):
        phase3_path = os.path.join(checkpoints_dir, 'phase3_best.pth')
        if not os.path.isfile(phase3_path):
            print(f"ERROR: {phase3_path} not found")
            return None
        print(f"  Checkpoint: Phase 3 (forced) — {phase3_path}")
        return load_model_from_checkpoint_path(phase3_path, device)
    if mode in ('auto', ''):
        return find_best_checkpoint(checkpoints_dir, splits_dir, device)
    raise ValueError(f"Unknown --checkpoint value {checkpoint!r}; use auto, phase2, or phase3.")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="PhilCry — Model Evaluation")
    parser.add_argument(
        '--test-suite',
        choices=('donate', 'filipino', 'both'),
        default='donate',
        help="Which held-out TEST CSV(s) to score: donate data/splits/test.csv, "
        "filipino data/splits/filipino/test.csv, or both.",
    )
    parser.add_argument(
        '--checkpoint',
        choices=('auto', 'phase2', 'phase3'),
        default='auto',
        help="auto = pick Phase 2 vs 3 using Donate val macro-F1 (unchanged legacy behaviour). "
        "phase3 = Filipino deployment checkpoint. phase2 = Donate-aligned checkpoint.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("PhilCry — Model Evaluation")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")

    ckpt_dir = CONFIG['checkpoints_dir']
    splits_dir = CONFIG['splits_dir']

    model = load_model_for_eval(ckpt_dir, splits_dir, device, args.checkpoint)
    if model is None:
        sys.exit(1)

    donate_test = os.path.join(splits_dir, 'test.csv')
    filipino_test = os.path.join(splits_dir, 'filipino', 'test.csv')

    ran = False
    report_runs: list[dict] = []
    if args.test_suite in ('donate', 'both'):
        if not os.path.exists(donate_test):
            print(f"  ERROR: Donate test CSV not found: {donate_test}")
            sys.exit(1)
        report_runs.append(
            evaluate_model(
                model,
                donate_test,
                device,
                suite_name='Donate-a-Cry test',
                cm_filename=(
                    'confusion_matrix.png'
                    if args.test_suite == 'donate'
                    else 'confusion_matrix_donate_test.png'
                ),
            )
        )
        ran = True

    if args.test_suite in ('filipino', 'both'):
        if not os.path.exists(filipino_test):
            print(f"  ERROR: Filipino test CSV not found: {filipino_test}")
            sys.exit(1)
        report_runs.append(
            evaluate_model(
                model,
                filipino_test,
                device,
                suite_name='Filipino test',
                cm_filename=(
                    'confusion_matrix_filipino_test.png'
                    if args.test_suite == 'both'
                    else 'confusion_matrix.png'
                ),
            )
        )
        ran = True

    if not ran:
        sys.exit(1)

    md_path, json_path = write_last_evaluation_files(
        runs=report_runs,
        checkpoint_mode=args.checkpoint,
        device=device,
    )
    print("\n" + "=" * 60)
    print("  SAVED EVALUATION REPORTS (open in any editor or VS Code preview)")
    print("=" * 60)
    print(f"    {md_path}")
    print(f"    {json_path}")
    print(f"  (timestamped copies live in the same folder: evaluation_*.md / .json)")
