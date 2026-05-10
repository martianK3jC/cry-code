"""
PhilCry — CNN14 backbone (Kong PANNs Cnn14) + 5-way infant cry head.

What this file does
-------------------
Defines the neural network class (backbone + head), loads pretrained AudioSet weights, and
implements ``forward`` / helpers — same file is deployed beside Pi inference code.

Tensor layout
-------------
  Spec from spectrogram.py: (B, 128, 155, 1). Internally permuted to (B, 1, mel, time)
  for the conv stack. Backbone returns a 2048-d embedding; head outputs logits then
  softmax in ``forward`` (training often uses ``get_logits`` + CrossEntropy instead).

Weights
-------
  ``load_pretrained_model`` pulls Zenodo ``Cnn14_mAP=0.431.pth``; PhilCry uses 128 mel
  bins so bn0 is interpolated from Kong's 64-bin stats when needed (see
  ``_interp_bn0_kong64_to_philcry128``). fc1/fc_audioset kept for Stage-1 gate export.

This exact file is also deployed to the RPi5 — do NOT have two versions.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG

# PANNs / AudioSet tagging CNN — Cnn14 (Kong et al.)
PANNS_WEIGHTS_URL = (
    "https://zenodo.org/records/3987831/files/"
    "Cnn14_mAP%3D0.431.pth?download=1"
)
PANNS_WEIGHTS_FILE = "Cnn14_mAP=0.431.pth"


def init_layer(layer):
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, "bias") and layer.bias is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn):
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock(nn.Module):
    """Two 3×3 convs + BN + ReLU + pooling (PANNs Cnn14)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=1, padding=1, bias=False
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.init_weight()

    def init_weight(self):
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(self, x, pool_size=(2, 2), pool_type="avg"):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "max":
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg":
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg+max":
            x = F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(
                x, kernel_size=pool_size
            )
        else:
            raise ValueError(f"Unknown pool_type {pool_type!r}")
        return x


class PANNsCnn14Backbone(nn.Module):
    """
    Cnn14 CNN stack on pre-computed log-mel input (no in-model STFT).

    Internal layout follows Kong et al.: convs see (batch, 1, time, mel).
    PhilCry tensors enter as (batch, 1, mel, time); we permute before bn0.

        Forward returns the 2048-d embedding after time/freq pooling (before fc1).
    """

    def __init__(self, mel_bins: int):
        super().__init__()
        self.mel_bins = mel_bins
        self.bn0 = nn.BatchNorm2d(mel_bins)

        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.conv_block5 = ConvBlock(512, 1024)
        self.conv_block6 = ConvBlock(1024, 2048)

        # Present for loading full Cnn14 checkpoints (unused in forward).
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, 527, bias=True)

        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def forward(self, x):
        """
        x: (batch, 1, mel_bins, time) — e.g. (B, 1, 128, 155)
        Returns: (batch, 2048) embedding
        """
        # (B, 1, mel, T) -> (B, 1, T, mel) — Kong conv layout
        x = x.permute(0, 1, 3, 2)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        x = self.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, pool_size=(1, 1), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)

        x = torch.mean(x, dim=3)
        x1, _ = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        return x1 + x2

    def get_blocks(self):
        """Progressive unfreeze: one entry per conv block."""
        return [
            self.conv_block1,
            self.conv_block2,
            self.conv_block3,
            self.conv_block4,
            self.conv_block5,
            self.conv_block6,
        ]


class DeepInfantModel(nn.Module):
    """
    PhilCry: PANNs Cnn14 backbone + 5-class head.

    Input:  (batch, 128, 155, 1) float32 log-mel spectrogram
    Output: (batch, 5) softmax probabilities

    Backbone embedding: CONFIG['embed_dim'] (2048 for Cnn14).
    Head: Linear(embed_dim → head_hidden) → ReLU → Dropout(CONFIG['dropout'])
          → Linear(head_hidden → n_classes). Training uses raw logits + CrossEntropyLoss.
    """

    def __init__(self):
        super().__init__()
        mel_bins = CONFIG["n_mels"]
        embed_dim = CONFIG["embed_dim"]
        head_hidden = CONFIG["head_hidden"]
        n_classes = CONFIG["n_classes"]
        dropout = CONFIG["dropout"]

        self.backbone = PANNsCnn14Backbone(mel_bins=mel_bins)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, n_classes),
        )

    def forward(self, x):
        # x arrives as (batch, height, width, channels) picture from spectrogram.py.
        x = x.permute(0, 3, 1, 2)  # reorder to what the CNN body expects
        embedding = self.backbone(x)  # long summary vector of the cry
        logits = self.head(embedding)  # five scores (not yet probabilities)
        return F.softmax(logits, dim=1)  # turn scores into percentages that sum to 100%

    def forward_embedding(self, x):
        x = x.permute(0, 3, 1, 2)
        return self.backbone(x)

    def forward_from_embedding(self, embedding):
        logits = self.head(embedding)
        return F.softmax(logits, dim=1)

    def get_logits(self, x):
        x = x.permute(0, 3, 1, 2)
        embedding = self.backbone(x)
        return self.head(embedding)

    def get_logits_from_embedding(self, embedding):
        return self.head(embedding)

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("  [Model] Backbone frozen")

    def unfreeze_last_n_blocks(self, n):
        for param in self.backbone.parameters():
            param.requires_grad = False

        blocks = self.backbone.get_blocks()
        total = len(blocks)
        start = max(0, total - n)
        for i in range(start, total):
            for param in blocks[i].parameters():
                param.requires_grad = True

        if n > 0:
            for param in self.backbone.bn0.parameters():
                param.requires_grad = True

        for param in self.head.parameters():
            param.requires_grad = True

        unfrozen = sum(1 for p in self.parameters() if p.requires_grad)
        tot = sum(1 for p in self.parameters())
        print(f"  [Model] Unfroze last {n} conv blocks (+ bn0 if n>0): {unfrozen}/{tot} params trainable")

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]


def download_pretrained_weights(weights_dir: str) -> str:
    """Fetch Cnn14 AudioSet checkpoint from Zenodo into checkpoints_dir if missing."""
    os.makedirs(weights_dir, exist_ok=True)
    weights_path = os.path.join(weights_dir, PANNS_WEIGHTS_FILE)

    if os.path.exists(weights_path):
        print(f"  Pretrained weights already exist: {weights_path}")
        return weights_path

    print("  Downloading PANNs Cnn14 weights...")
    print(f"  URL: {PANNS_WEIGHTS_URL}")
    urllib.request.urlretrieve(PANNS_WEIGHTS_URL, weights_path)
    size_mb = os.path.getsize(weights_path) / (1024 * 1024)
    print(f"  Downloaded: {size_mb:.1f} MB → {weights_path}")
    return weights_path


def _strip_module_prefix(keys: dict) -> dict:
    return { (k[len("module.") :] if str(k).startswith("module.") else k): v for k, v in keys.items() }


def _interp_bn0_kong64_to_philcry128(backbone: PANNsCnn14Backbone, pretrained_raw: dict) -> bool:
    """
    Zenodo ``Cnn14_mAP=0.431`` uses bn0 over **64** mel bins; PhilCry keeps **128** mel bins so
    ``bn0`` does not shape-match when loading weights. Leaving bn0 randomly initialised breaks
    ``fc_audioset`` tagging (scores ~1e-6 on real audio). Stretch Kong's bn0 tensors along mel.
    """
    tgt = backbone.bn0.num_features
    w = pretrained_raw.get("bn0.weight")
    if w is None or tuple(w.shape) != (64,):
        return False
    if tgt <= 64:
        return False

    bn = backbone.bn0
    old_ax = np.arange(64.0)
    new_ax = np.linspace(0.0, 63.0, num=int(tgt))
    suffixes = ("weight", "bias", "running_mean", "running_var")
    try:
        with torch.no_grad():
            for suf in suffixes:
                tt = pretrained_raw.get(f"bn0.{suf}")
                if tt is None or list(tt.shape)[0] != 64:
                    return False
                arr = tt.detach().float().cpu().numpy().astype(np.float64)
                inter = np.interp(new_ax, old_ax, arr).astype(np.float32)
                getattr(bn, suf).copy_(torch.from_numpy(inter))
            tracked = pretrained_raw.get("bn0.num_batches_tracked")
            if tracked is not None and hasattr(bn, "num_batches_tracked"):
                bn.num_batches_tracked.copy_(tracked)
        return True
    except Exception:
        return False


def load_pretrained_model(weights_dir: str = None, device: str = "cpu") -> DeepInfantModel:
    """
    Build DeepInfantModel and load Cnn14 AudioSet weights into the backbone
    (conv_block*, fc1, fc_audioset). Skips spectrogram/mel modules and any
    tensor whose shape does not match before load. Zenodo bn0 uses 64 mel channels;
    PhilCry uses CONFIG ``n_mels`` — when that is 128, Kong's bn0 stats are interpolated
    to 128 so ``fc_audioset`` ONNX gate gets sensible activations.
    """
    if weights_dir is None:
        weights_dir = CONFIG["checkpoints_dir"]

    model = DeepInfantModel()
    weights_path = download_pretrained_weights(weights_dir)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

    if "model" in checkpoint:
        pretrained_dict = checkpoint["model"]
    else:
        pretrained_dict = checkpoint

    pretrained_raw = _strip_module_prefix(dict(pretrained_dict))

    skip_prefixes = ("spectrogram_extractor.", "logmel_extractor.")  # Kong mel front-end not used
    model_dict = model.backbone.state_dict()
    pretrained_filtered = {}
    # Copy only tensors that exist in our backbone **and** match shape (head differs)
    for k, v in pretrained_dict.items():
        if k.startswith(skip_prefixes):
            continue
        if k in model_dict and v.shape == model_dict[k].shape:
            pretrained_filtered[k] = v

    model.backbone.load_state_dict(pretrained_filtered, strict=False)
    bn0_ok = False
    if "bn0.weight" not in pretrained_filtered and model.backbone.bn0.num_features == 128:
        bn0_ok = _interp_bn0_kong64_to_philcry128(model.backbone, pretrained_raw)

    loaded = len(pretrained_filtered)
    total = len(model_dict)
    print(f"  Loaded {loaded}/{total} pretrained backbone parameters (Cnn14)")
    if bn0_ok:
        print(
            "  ✓ bn0: interpolated Kong 64-mel BatchNorm weights → PhilCry "
            f"{model.backbone.bn0.num_features} mel bins"
        )

    return model.to(device)


if __name__ == "__main__":
    print("=" * 60)
    print("PhilCry - Cnn14 Model Test")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    model = load_pretrained_model(device=device)
    model.eval()

    dummy = torch.randn(1, 128, 155, 1).to(device)
    with torch.no_grad():
        output = model(dummy)
    print(f"  Input shape:  (1, 128, 155, 1)")
    print(f"  Output shape: {output.shape}")
    print(f"  Output sum:   {output.sum().item():.4f} (should be ~1.0)")
    print(f"  Output:       {output.cpu().numpy()}")

    with torch.no_grad():
        emb = model.forward_embedding(dummy)
    print(f"  Embedding shape: {emb.shape}")

    model.freeze_backbone()
    print(f"  Trainable after freeze: {len(model.get_trainable_params())}")

    model.unfreeze_last_n_blocks(2)
    print(f"  Trainable after unfreeze(2): {len(model.get_trainable_params())}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    print("  OK: Model test passed")
