"""
PhilCry — ONNX export for Raspberry Pi inference.

What this file does
-------------------
Converts Phase 2/3 PyTorch checkpoints to **ONNX** files the Pi can run, checks them with ONNX
Runtime, and optionally copies ONNX + matching Python helpers into ``../rpi5/``.

Plain English
-------------
A **checkpoint** is the trained “brain” saved as a heavy PyTorch file. The Raspberry Pi cannot
run that format quickly, so this script **converts** the brain into **ONNX** — a portable recipe
other programs (including the Pi demo app) can run fast. After conversion we optionally **copy**
the ONNX file plus small helper scripts into the Pi folder so deployment matches laptop math.

Graph
-----
  Input tensor name: ``spectrogram`` shape (N, 128, 155, 1)  →  output ``class_probs`` (N, 5).

After export, ``validate_onnx`` runs ONNX Runtime smoke test. ``deploy_to_rpi5`` copies ONNX +
matching preprocess.py / spectrogram.py / config.py into ../rpi5/ unless ``--onnx-only``
(syncs weights only) or ``--no-deploy``.

Examples (laptop, run from ``deepinfant/cnn14``):

  # Default: Phase 3 only → ``export/`` + copy to ``../rpi5/``
  python export.py

  # Phase 2 (Donate-aligned) only
  python export.py --from-phase 2

  # Both checkpoints (``philcry_phase2.onnx`` + phase-3 default basename)
  python export.py --both-phases --onnx-only

  # PANNs AudioSet Stage-1 cry gate ONNX (Pi ``stage1_mode=panns_audioset``)
  python export_panns_cry_gate.py
  python export.py --export-panns-cry-gate   # same model; bundles deploy copy when not --no-deploy

  ONNX only (do not overwrite Pi ``config.py``): add ``--onnx-only``.
  Export without copying: add ``--no-deploy``.
"""

import os
import sys
import shutil
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG
from evaluate import (
    load_model_from_checkpoint_path,
    resolve_production_checkpoint_path,
)


def export_to_onnx(model, export_dir, device='cpu', *, output_basename=None):
    """
    Trace ``DeepInfantModel.forward`` (softmax output) via torch.onnx.export.

    Dummy input matches CONFIG ``spec_shape``; dynamic batch dim so Pi can use N=1.
    """
    os.makedirs(export_dir, exist_ok=True)
    # CONFIG may store Pi absolute path — always write under ``export_dir`` using the basename only.
    if output_basename:
        onnx_name = os.path.basename(str(output_basename))
    else:
        onnx_name = os.path.basename(str(CONFIG.get('onnx_filename', 'philcry_final.onnx')))
    onnx_path = os.path.join(export_dir, onnx_name)

    model = model.to(device)
    model.eval()

    spec = tuple(CONFIG.get('spec_shape', (128, 155, 1)))
    if len(spec) != 3:
        raise ValueError(f'CONFIG spec_shape must be (H,W,C), got {spec}')
    dh, dw, dc = spec
    dummy_shape = (1, dh, dw, dc)
    dummy_input = torch.randn(*dummy_shape).to(device)

    opset = int(CONFIG.get('onnx_opset_version', 17))
    print(f"  Exporting to ONNX (opset {opset})...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=['spectrogram'],
        output_names=['class_probs'],
        dynamic_axes={
            'spectrogram': {0: 'batch_size'},
            'class_probs':  {0: 'batch_size'},
        },
        opset_version=opset,
        export_params=True,
    )
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"  ✓ Exported: {onnx_path} ({size_mb:.1f} MB)")
    return onnx_path


def validate_onnx(onnx_path):
    """Validate ONNX model with ONNX Runtime."""
    import onnxruntime as ort

    print(f"\n  Validating ONNX model...")
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    input_name = sess.get_inputs()[0].name
    print(f"  Input name: {input_name}")
    print(f"  Input shape: {sess.get_inputs()[0].shape}")

    spec = tuple(CONFIG.get('spec_shape', (128, 155, 1)))
    if len(spec) != 3:
        raise ValueError(f'CONFIG spec_shape must be (H,W,C), got {spec}')
    dh, dw, dc = spec
    dummy_np = np.random.randn(1, dh, dw, dc).astype(np.float32)
    out = sess.run(None, {input_name: dummy_np})

    ncls = int(CONFIG.get('n_classes', 5))
    assert out[0].shape == (1, ncls), f"Output shape mismatch: {out[0].shape}"
    prob_sum = float(out[0].sum())
    assert abs(prob_sum - 1.0) < 1e-4, f"Probabilities do not sum to 1: {prob_sum}"

    print(f"  Output shape: {out[0].shape}")
    print(f"  Probability sum: {prob_sum:.6f}")
    print(f"  ✓ ONNX export valid!")


def deploy_to_rpi5(export_dir, rpi5_dir, cnn14_dir, *, onnx_basenames: list[str] | None = None):
    """Copy ONNX file(s) plus shared cnn14 assets from cnn14/ to rpi5/ directory."""
    os.makedirs(rpi5_dir, exist_ok=True)

    if onnx_basenames is None:
        onnx_basenames = [
            os.path.basename(str(CONFIG.get('onnx_filename', 'philcry_final.onnx')))
        ]

    copies: list[tuple[str, str]] = []
    for onnx_name in onnx_basenames:
        onnx_name = os.path.basename(onnx_name)
        copies.append((
            os.path.join(export_dir, onnx_name),
            os.path.join(rpi5_dir, onnx_name),
        ))

    copies += [
        (os.path.join(cnn14_dir, 'preprocess.py'),
         os.path.join(rpi5_dir, 'preprocess.py')),
        (os.path.join(cnn14_dir, 'spectrogram.py'),
         os.path.join(rpi5_dir, 'spectrogram.py')),
        (os.path.join(cnn14_dir, 'config.py'),
         os.path.join(rpi5_dir, 'config.py')),
    ]

    gate_bn = os.path.basename(str(CONFIG.get('stage1_panns_onnx_filename', 'panns_stage1_baby_so_gate.onnx')))
    gate_src = os.path.join(export_dir, gate_bn)
    if os.path.isfile(gate_src):
        copies.append((gate_src, os.path.join(rpi5_dir, gate_bn)))

    print(f"\n  Deploying to RPi5 directory: {rpi5_dir}")
    for src, dst in copies:
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"    {os.path.basename(src)} → rpi5/")
        else:
            print(f"    ⚠ Not found: {src}")

    print(f"  ✓ Deploy package ready")


def sync_onnx_to_rpi5_local(export_dir, rpi5_dir, onnx_name: str):
    """Copy only ONNX into repo ``rpi5/`` (does not touch config / mic / LCD settings)."""
    os.makedirs(rpi5_dir, exist_ok=True)
    onnx_name = os.path.basename(onnx_name)
    src = os.path.join(export_dir, onnx_name)
    dst = os.path.join(rpi5_dir, onnx_name)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"No exported ONNX at {src}; run export first.")
    shutil.copy2(src, dst)
    print(f"  ✓ ONNX only → rpi5/{onnx_name} (config.py unchanged)")


def resolve_checkpoint_for_export(ckpt_dir: str, from_phase: int) -> tuple[str, str]:
    """
    Returns ``(checkpoint_path, onnx_output_basename)``.
    Phase 3 uses ``phase3_best.pth`` if present else falls back like ``resolve_production_checkpoint_path``.
    Phase 2 always uses ``phase2_best.pth``.
    """
    from_phase = int(from_phase)
    if from_phase == 2:
        p = os.path.join(ckpt_dir, 'phase2_best.pth')
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Phase 2 checkpoint not found: {p}")
        return p, 'philcry_phase2.onnx'
    if from_phase != 3:
        raise ValueError(f"from_phase must be 2 or 3, got {from_phase}")

    p3 = os.path.join(ckpt_dir, 'phase3_best.pth')
    if os.path.isfile(p3):
        return p3, os.path.basename(str(CONFIG.get('onnx_filename', 'philcry_final.onnx')))
    prod = resolve_production_checkpoint_path(ckpt_dir)
    if prod:
        return prod, os.path.basename(str(CONFIG.get('onnx_filename', 'philcry_final.onnx')))
    raise FileNotFoundError(
        f"No phase3_best.pth in {ckpt_dir} and resolve_production_checkpoint_path returned nothing."
    )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="PhilCry — ONNX Export")
    parser.add_argument(
        '--onnx-only',
        action='store_true',
        help="After export + validate: copy ONNX to ../rpi5/ only (no config/preprocess/spectrogram overwrite).",
    )
    parser.add_argument(
        '--no-deploy',
        action='store_true',
        help="Skip all copies to ../rpi5/ (writes ONNX under export_dir only).",
    )
    parser.add_argument(
        '--from-phase',
        type=int,
        choices=(2, 3),
        default=None,
        help="Single checkpoint: 2 → philcry_phase2.onnx; 3 → Phase 3 (default ONNX basename). Ignored if --both-phases.",
    )
    parser.add_argument(
        '--both-phases',
        action='store_true',
        help='Export Phase 2 and Phase 3 to two ONNX files; deploy/sync both (recommended for Pi A/B testing).',
    )
    parser.add_argument(
        '--export-panns-cry-gate',
        action='store_true',
        help='Also export PANNs AudioSet Stage-1 cry gate ONNX (see export_panns_cry_gate.py).',
    )
    args = parser.parse_args()

    print("=" * 60)
    print("PhilCry — ONNX Export")
    print("=" * 60)

    device = 'cpu'  # Export on CPU

    export_dir = CONFIG['export_dir']
    project_root = CONFIG['project_root']
    cnn14_dir = os.path.join(project_root, 'cnn14')
    rpi5_dir = os.path.join(project_root, 'rpi5')

    ckpt_dir = CONFIG['checkpoints_dir']

    if args.both_phases:
        if args.from_phase is not None:
            print("  Note: --both-phases ignores --from-phase.")
        phases = [2, 3]
    elif args.from_phase is not None:
        phases = [args.from_phase]
    else:
        phases = [3]

    onnx_paths: list[str] = []
    for ph in phases:
        try:
            ckpt_path, output_basename = resolve_checkpoint_for_export(ckpt_dir, ph)
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            sys.exit(1)

        print(f"\n  Phase {ph}: loading {ckpt_path}")
        print(f"  Phase {ph}: ONNX basename {output_basename}")

        model = load_model_from_checkpoint_path(ckpt_path, device)
        if model is None:
            print("ERROR: No checkpoint loaded. Run train.py first.")
            sys.exit(1)

        onnx_path = export_to_onnx(model, export_dir, device, output_basename=output_basename)
        validate_onnx(onnx_path)
        onnx_paths.append(onnx_path)
        del model

    if args.export_panns_cry_gate:
        from export_panns_cry_gate import export_gate_onnx

        gate_bn = os.path.basename(str(CONFIG.get('stage1_panns_onnx_filename', 'panns_stage1_baby_so_gate.onnx')))
        gate_path = os.path.join(export_dir, gate_bn)
        print("\n  PANNs Stage-1 cry gate ONNX …")
        _raw_idx = CONFIG.get('stage1_panns_export_indices', (22, 23))
        gate_indices = tuple(int(x) for x in _raw_idx) if isinstance(_raw_idx, (list, tuple)) and _raw_idx else (22, 23)
        export_gate_onnx(gate_path, indices=gate_indices, device=device)

    onnx_basenames = [os.path.basename(p) for p in onnx_paths]

    if args.no_deploy:
        print("\n  ✓ Done (--no-deploy: ONNX under export_dir only).")
    elif args.onnx_only:
        for bn in onnx_basenames:
            sync_onnx_to_rpi5_local(export_dir, rpi5_dir, bn)
        if args.export_panns_cry_gate:
            gbn = os.path.basename(str(CONFIG.get('stage1_panns_onnx_filename', 'panns_stage1_baby_so_gate.onnx')))
            if os.path.isfile(os.path.join(export_dir, gbn)):
                sync_onnx_to_rpi5_local(export_dir, rpi5_dir, gbn)
        print("\n  ✓ Done (--onnx-only: ONNX file(s) in rpi5/, config/audio/LCD untouched).")
    else:
        deploy_to_rpi5(export_dir, rpi5_dir, cnn14_dir, onnx_basenames=onnx_basenames)
        print("\n  ✓ Done (full deploy copy to rpi5/).")
