"""
PhilCry — export PANNs Cnn14 **AudioSet** cry tagger for Pi Stage 1.

What this file does
-------------------
Builds a small **“is this cry-like?”** ONNX subgraph from the same Cnn14 weights (AudioSet head
indices) for Raspberry Pi **stage 1** gating — separate from the 5-class cry classifier export.

Plain English
-------------
Before the 5-way “hungry/tired/…” brain runs, the Pi can run a lighter YES/NO style
question: “does this 5-second slice sound baby-cry-ish?”. That gate uses a tiny network
sliced out of the famous AudioSet CNN. This script saves that mini-network as ONNX.

Uses pretrained ``Cnn14_mAP=0.431.pth`` (same Zenodo weights as PhilCry backbone):
``fc1`` → ReLU → ``fc_audioset`` → sigmoid on selected class indices.

Default indices from CONFIG ``stage1_panns_export_indices`` — **22** = *Crying, sobbing*;
**23** = *Baby cry, infant cry* (Kong ``class_labels_indices.csv`` ordering).

Run from ``deepinfant/cnn14``::

    python export_panns_cry_gate.py

ONNX is written under CONFIG ``export_dir`` as CONFIG ``stage1_panns_onnx_filename``
(default ``panns_stage1_baby_so_gate.onnx``) unless ``-o`` is set.

Copy next to ``rpi5/main.py`` (or Pi deploy dir); CONFIG keys ``stage1_mode``, ``stage1_panns_*``.
The Pi computes mel via ``waveform_to_panns_gate_spec_batch`` (Kong-like log-power, **no**
classifier z-score). Re-run this exporter after BN0-fix / mel-alignment commits so ONNX matches.
Stage-1 load/scoring lives in ``rpi5/stage1_panns_audioset.py``.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG
from model import load_pretrained_model


class PANNsAudiosetCryGate(nn.Module):
    """Log-mel (N,H,W,C) → sigmoid scores for a subset of AudioSet classes."""

    def __init__(self, backbone, indices: tuple[int, ...]):
        super().__init__()
        self.backbone = backbone
        idx = torch.tensor(indices, dtype=torch.long)
        self.register_buffer("class_indices", idx)

    def forward(self, spectrogram_nhwc: torch.Tensor) -> torch.Tensor:
        x = spectrogram_nhwc.permute(0, 3, 1, 2)
        emb = self.backbone(x)
        h = torch.relu_(self.backbone.fc1(emb))
        logits = self.backbone.fc_audioset(h)
        sel = logits.index_select(1, self.class_indices)
        return torch.sigmoid(sel)


def export_gate_onnx(
    out_path: str,
    indices: tuple[int, ...],
    device: str = "cpu",
) -> str:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    model = load_pretrained_model(device=device)
    model.eval()
    gate = PANNsAudiosetCryGate(model.backbone, indices).to(device)
    gate.eval()

    spec = tuple(CONFIG.get("spec_shape", (128, 155, 1)))
    if len(spec) != 3:
        raise ValueError(f"CONFIG spec_shape must be (H,W,C), got {spec}")
    dh, dw, dc = spec
    dummy = torch.randn(1, dh, dw, dc, device=device)
    opset = int(CONFIG.get("onnx_opset_version", 17))

    print(f"  Exporting PANNs cry gate ONNX → {out_path}")
    print(f"  AudioSet indices (sigmoid outputs): {indices}")
    torch.onnx.export(
        gate,
        dummy,
        out_path,
        input_names=["spectrogram"],
        output_names=["audioset_tag_probs"],
        dynamic_axes={
            "spectrogram": {0: "batch_size"},
            "audioset_tag_probs": {0: "batch_size"},
        },
        opset_version=opset,
        export_params=True,
    )
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  ✓ {out_path} ({size_mb:.1f} MB)")

    import onnxruntime as ort

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x = np.random.randn(1, dh, dw, dc).astype(np.float32)
    y = sess.run(None, {in_name: x})[0]
    assert y.shape[-1] == len(indices), f"bad output shape {y.shape}"
    print(f"  ✓ ORT smoke OK → output shape {y.shape}")
    return out_path


def _indices_from_config() -> tuple[int, ...]:
    raw = CONFIG.get("stage1_panns_export_indices", (22, 23))
    if isinstance(raw, (list, tuple)) and raw:
        return tuple(int(x) for x in raw)
    return (22, 23)


def main():
    ap = argparse.ArgumentParser(description="Export PANNs AudioSet cry gate ONNX for Pi Stage 1")
    ap.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=None,
        help=(
            "AudioSet class indices in output channel order "
            "(default: CONFIG stage1_panns_export_indices — usually 22=Crying/sobbing, 23=Baby cry)"
        ),
    )
    ap.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output .onnx path (default: export_dir / CONFIG stage1_panns_onnx_filename)",
    )
    args = ap.parse_args()
    indices = tuple(args.indices) if args.indices is not None else _indices_from_config()
    if any(i < 0 or i >= 527 for i in indices):
        raise SystemExit("indices must be in [0, 526] for AudioSet / PANNs fc_audioset")

    export_dir = CONFIG["export_dir"]
    default_out = os.path.join(
        export_dir,
        os.path.basename(str(CONFIG.get("stage1_panns_onnx_filename", "panns_stage1_baby_so_gate.onnx"))),
    )
    out_path = os.path.abspath(args.output or default_out)

    print("=" * 60)
    print("PhilCry — PANNs Stage-1 cry gate ONNX")
    print("=" * 60)
    export_gate_onnx(out_path, indices, device="cpu")
    print("\n  Deploy: copy ONNX next to rpi5/main.py (or run export.py full deploy).")


if __name__ == "__main__":
    main()
