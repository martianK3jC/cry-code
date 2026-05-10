#!/usr/bin/env python3
"""
PhilCry CNN14 — single entry point for the full laptop pipeline.

Runs in order: preprocess → Filipino manifest → dataset → SMOTE embeddings →
train → evaluate → domain/age-group study → ONNX export + rpi5 deploy copy.

Unknown CLI arguments are forwarded only to evaluate_domain_age.py
(e.g. --finetune, --filipino_train_csv, custom --out_dir).

"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

CNN14_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cnn14")

STEPS_BEFORE_DOMAIN = (
    "preprocess.py",
    "rebuild_filipino_manifest.py",
    "dataset.py",
    "smote_embeddings.py",
    "train.py",
    "evaluate.py",
)


def _run_script(script_name: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, script_name]
    if extra_args:
        cmd.extend(extra_args)
    print("\n" + "=" * 60)
    print("Running:", " ".join(cmd))
    print("=" * 60)
    r = subprocess.run(cmd, cwd=CNN14_DIR)
    if r.returncode != 0:
        print(f"\nPipeline stopped: {script_name} exited with code {r.returncode}")
        sys.exit(r.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full CNN14 pipeline including domain/age evaluation.",
    )
    _, domain_age_extra = parser.parse_known_args()

    if not os.path.isdir(CNN14_DIR):
        print(f"ERROR: CNN14 directory not found: {CNN14_DIR}")
        sys.exit(1)

    for script in STEPS_BEFORE_DOMAIN:
        _run_script(script)

    cmd_suffix = domain_age_extra if domain_age_extra else None
    _run_script("evaluate_domain_age.py", cmd_suffix)

    _run_script("export.py")

    print("\n" + "=" * 60)
    print("CNN14 pipeline finished (train → evaluate → domain/age study → export).")
    print("=" * 60)


if __name__ == "__main__":
    main()
