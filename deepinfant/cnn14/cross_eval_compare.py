"""
PhilCry — Cross-domain evaluation (Phase 2 vs Phase 3).

What this file does
-------------------
Side-by-side **Macro-F1** (and optional accuracy) for **two checkpoints** on Donate test, Filipino
test, and a simple concatenated “mixed” list — thesis-friendly domain comparison in one run.

Plain English
-------------
We take **two saved models** (often “mostly international” vs “tuned on Filipino homes”)
and grade them on the same three homework piles:
  • international test set
  • Filipino test set
  • a simple combined pile (not a perfect statistic — just a rough gut check)

Scores focus on macro-F1 (“fair average across cry types”). Optional flags save pretty
confusion-matrix pictures for the thesis.

Technical names for the three piles (same idea as above): Donate-a-Cry TEST, Filipino TEST,
and Mixed TEST (concatenated rows — one pooled Macro-F1; a blunt “overall” cue, not a formal
domain-balanced benchmark).

Reports Macro-F1 (primary) plus optional accuracy. Use alongside per-domain plots
from evaluate.py (`--test-suite`).

Run from repo (or CNN14 dir):
  cd deepinfant/cnn14 && python cross_eval_compare.py
  python cross_eval_compare.py --save-cms
"""

import argparse
import os
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG
from evaluate import load_model_from_checkpoint_path, score_test_csv


def _write_mixed_csv(donate_csv: str, filipino_csv: str, out_path: str) -> int:
    d1 = pd.read_csv(donate_csv)
    d2 = pd.read_csv(filipino_csv)
    merged = pd.concat([d1, d2], ignore_index=True)
    merged.to_csv(out_path, index=False)
    return len(merged)


def _save_cm(cm: np.ndarray, label_names: list, path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.colorbar(im)
    n = len(label_names)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(label_names, rotation=45, ha="right")
    ax.set_yticklabels(label_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    mx = float(cm.max()) if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if mx > 0 and cm[i, j] > mx / 2 else "black",
            )
    plt.tight_layout()
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Phase 2 vs Phase 3 on Donate, Filipino, and mixed TEST CSVs."
    )
    parser.add_argument(
        "--save-cms",
        action="store_true",
        help="Save six confusion-matrix PNGs under export/ (cross_eval_p2_* / cross_eval_p3_*).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="cpu or cuda (default: auto)",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = CONFIG["checkpoints_dir"]
    splits_dir = CONFIG["splits_dir"]
    donate_test = os.path.join(splits_dir, "test.csv")
    filipino_test = os.path.join(splits_dir, "filipino", "test.csv")
    p2_path = os.path.join(ckpt_dir, "phase2_best.pth")
    p3_path = os.path.join(ckpt_dir, "phase3_best.pth")

    for label, path in (
        ("Donate test CSV", donate_test),
        ("Filipino test CSV", filipino_test),
        ("Phase 2 checkpoint", p2_path),
        ("Phase 3 checkpoint", p3_path),
    ):
        if not os.path.isfile(path):
            print(f"ERROR: missing {label}: {path}", file=sys.stderr)
            return 1

    print("=" * 72)
    print("PhilCry — cross-domain comparison (Phase 2 vs Phase 3, held-out TEST only)")
    print("=" * 72)
    print(f"  Device: {device}")
    print(f"  Donate test:   {donate_test}")
    print(f"  Filipino test: {filipino_test}")

    mixed_fd, mixed_path = tempfile.mkstemp(suffix=".csv", prefix="philcry_mixed_test_")
    os.close(mixed_fd)
    try:
        n_donate = len(pd.read_csv(donate_test))
        n_filipino = len(pd.read_csv(filipino_test))
        n_mixed = _write_mixed_csv(donate_test, filipino_test, mixed_path)
        if n_mixed != n_donate + n_filipino:
            print(
                f"  WARNING: mixed row count {n_mixed} != {n_donate} + {n_filipino}; "
                "check for duplicate indices or CSV issues.",
                file=sys.stderr,
            )

        suite_cols = [
            (f"Donate test (n={n_donate})", "donate", donate_test),
            (f"Filipino test (n={n_filipino})", "filipino", filipino_test),
            (f"Mixed test (n={n_mixed})", "mixed", mixed_path),
        ]

        checkpoints = [
            ("Phase 2", p2_path, "p2"),
            ("Phase 3", p3_path, "p3"),
        ]

        # rows: phase -> list of metrics per suite
        grid: list[tuple[str, list[dict]]] = []
        export_dir = CONFIG["export_dir"]

        for ck_label, ck_path, slug in checkpoints:
            print(f"\n  Loading {ck_label}: {ck_path}")
            model = load_model_from_checkpoint_path(ck_path, device)
            suite_metrics: list[dict] = []
            for col_title, col_slug, csv_path in suite_cols:
                met = score_test_csv(model, csv_path, device)
                suite_metrics.append(met)
                if args.save_cms:
                    cm_path = os.path.join(
                        export_dir, f"cross_eval_{slug}_{col_slug}.png"
                    )
                    _save_cm(
                        met["confusion_matrix"],
                        met["label_names"],
                        cm_path,
                        title=f"{ck_label} — {col_title.split(' (')[0]}",
                    )
                    print(f"    Saved {cm_path}")
            grid.append((ck_label, suite_metrics))
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

        # ── Print Macro-F1 matrix ─────────────────────────────────────
        w = 22
        print("\n" + "=" * 72)
        print("MACRO-F1 (higher is better; primary metric in this project)")
        print("=" * 72)
        header = f"{'Checkpoint':<{w}}" + "".join(
            f"{c[0].split(' (')[0]:>20}" for c in suite_cols
        )
        print(header)
        print("-" * len(header))
        for ck_label, suite_metrics in grid:
            cells = "".join(f"{m['macro_f1']:>20.4f}" for m in suite_metrics)
            print(f"{ck_label:<{w}}{cells}")

        print("\n  Winner per column (Macro-F1):")
        for j, (col_title, _, _) in enumerate(suite_cols):
            f2 = grid[0][1][j]["macro_f1"]
            f3 = grid[1][1][j]["macro_f1"]
            if abs(f2 - f3) < 1e-9:
                who = "Tie"
            elif f2 > f3:
                who = "Phase 2"
            else:
                who = "Phase 3"
            short = col_title.split(" (")[0]
            print(f"    {short:<18}  {who}  (P2={f2:.4f} vs P3={f3:.4f})")

        mean_p2 = float(np.mean([grid[0][1][j]["macro_f1"] for j in range(3)]))
        mean_p3 = float(np.mean([grid[1][1][j]["macro_f1"] for j in range(3)]))
        print("\n  Simple mean Macro-F1 across the three test definitions:")
        print(f"    Phase 2: {mean_p2:.4f}")
        print(f"    Phase 3: {mean_p3:.4f}")
        if abs(mean_p2 - mean_p3) < 1e-9:
            print("    → Tie on mean across domains (informal summary only).")
        elif mean_p2 > mean_p3:
            print("    → Phase 2 higher on this informal average.")
        else:
            print("    → Phase 3 higher on this informal average.")

        # ── Accuracy (secondary) ─────────────────────────────────────
        print("\n" + "=" * 72)
        print("ACCURACY (secondary — can hide class imbalance)")
        print("=" * 72)
        print(header)
        print("-" * len(header))
        for ck_label, suite_metrics in grid:
            cells = "".join(f"{m['accuracy']:>20.4f}" for m in suite_metrics)
            print(f"{ck_label:<{w}}{cells}")

        print(
            "\n  Note: “Mixed” pools two domains with different class priors; "
            "prefer per-column Donate vs Filipino when choosing a deployment profile."
        )
        print("=" * 72)

    finally:
        try:
            os.unlink(mixed_path)
        except OSError:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
