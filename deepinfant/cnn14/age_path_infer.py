"""
Infer infant age band from folder/filename patterns in Filipino corpus paths.

What this file does
-------------------
Pure **string parsing**: maps a file path to an age bucket tag (or month proxy) for reporting in
``evaluate_domain_age.py`` — not used as a training feature for the 5-class model.

Plain English
-------------
Audio files often live in **folders whose names hint at the baby’s age** (for example “0_3_mo” or
“6-12”). This file **reads those text hints** from the full path string — like scanning a street
address for the neighborhood name. It does **not** listen to the audio; it only looks at how the
file was organized on disk.

That age label is used **only** when we write reports in evaluate_domain_age.py (e.g. “how well
does the model do for younger vs older infants?”). The **main cry classifier is not trained on
these path tags** — standard 5-class training ignores this, by design.

Three outcome buckets only: roughly **0–3 months**, **4–6 months**, and **7–12 months**.

Folder aliases for the oldest band (study convention — several naming styles mean the same tier):
  • Explicit 7–12 (or 7_12) mo
  • 6–12 mo naming is treated as the same 7–12 tier
  • 7–8 mo naming is folded into the 7–12 tier

Donate-a-Cry paths typically have no such tags → we return None / NaN downstream.
Numeric months map to evaluate_domain_age.months_to_age_group(): (0,3], (3,6], (6,12].
"""

from __future__ import annotations

# ``re`` = “regular expressions”: patterns that find age-like text inside folder names.
import re
from typing import Optional

import numpy as np

# Human-readable labels keyed by short machine codes (for tables and plots).
AGE_BUCKET_LABELS = {
    "0_3_mo": "0–3 months",
    "4_6_mo": "4–6 months",
    "7_12_mo": "7–12 months (folder may read 6–12 or 7–8)",
}

# Same three keys as PATH tags (evaluation report); shorter strings for cramped table headers.
PATH_AGE_BAND_TAG_LABELS = {
    "0_3_mo": "0–3 mo",
    "4_6_mo": "4–6 mo",
    "7_12_mo": "7–12 mo (includes 6–12 and 7–8 folder aliases)",
}


def infer_age_months_from_filepath(filepath: str) -> Optional[float]:
    """
    Pick a **single representative month number** so other code can bin it into an age stage.

    We use simple “middle-ish” numbers (1.5, 5.0, 9.5) so months_to_age_group() lands in the
    right bucket — the exact float is not clinical precision, just routing into the right bin.
    """
    # Normalize slashes and case so Windows vs Linux paths behave the same.
    s = filepath.replace("\\", "/").lower()
    # Walk folder-by-folder (and the filename is the last “part”): first strong match wins.
    for part in s.split("/"):
        # Oldest tier checked first so “7_12” inside a longer path does not get skipped.
        if _matches_7_12_tier(part):
            return 9.5
        if _matches_4_6_band(part):
            return 5.0
        if _matches_0_3_band(part):
            return 1.5
    # No age-like token found anywhere in the path.
    return None


def infer_path_age_band_tag(filepath: str) -> Optional[str]:
    """
    Return a **short stable tag** for the age tier: '0_3_mo' | '4_6_mo' | '7_12_mo' | None.

    Paths that only say e.g. 6–12 or 7–8 still tag as ``7_12_mo`` (same convention as above).
    """
    s = filepath.replace("\\", "/").lower()
    for part in s.split("/"):
        if _matches_7_12_tier(part):
            return "7_12_mo"
        if _matches_4_6_band(part):
            return "4_6_mo"
        if _matches_0_3_band(part):
            return "0_3_mo"
    return None


def infer_age_bucket_key(filepath: str) -> Optional[str]:
    """Stable key for tables: '0_3_mo' | '4_6_mo' | '7_12_mo' | None — derived via the month proxy."""
    m = infer_age_months_from_filepath(filepath)
    if m is None:
        return None
    if m <= 3.0:
        return "0_3_mo"
    if m <= 6.0:
        return "4_6_mo"
    return "7_12_mo"


def age_group_from_months(months: Optional[float]) -> Optional[str]:
    """
    Turn a real **month count** (if you already have one) into the same stage keys as evaluation.

    Same bins as evaluate_domain_age.months_to_age_group (0–3], (3–6], (6–12] mo.
    Stage key stays ``later_6_12mo`` for downstream JSON compatibility; prose uses 7–12 mo tier.
    """
    # Missing or “not a number” → we cannot assign an age stage.
    if months is None or (isinstance(months, float) and np.isnan(months)):
        return None
    m = float(months)
    # Guardrail: infant study scope is first year; junk values stay unlabeled.
    if m <= 0.0 or m > 12.0:
        return None
    if m <= 3.0:
        return "early_neonatal_0_3mo"
    if m <= 6.0:
        return "developing_3_6mo"
    return "later_6_12mo"


def _matches_0_3_band(part: str) -> bool:
    """True if this path segment looks like ‘zero to three months’ in common folder spellings."""
    return bool(
        re.search(r"\b0[\s_\-]*3\s*m?", part)
        or re.search(r"\b0[\s_\-]*3\s*mo", part)
        or "0-3" in part
        or "0_3" in part
    )


def _matches_4_6_band(part: str) -> bool:
    """True if this path segment looks like ‘four to six months’."""
    return bool(
        re.search(r"\b4[\s_\-]*6\s*m?", part)
        or re.search(r"\b4[\s_\-]*6\s*mo", part)
        or "4-6" in part
        or "4_6" in part
    )


def _matches_6_12_or_7_12_alias(part: str) -> bool:
    """Older-infant tier when folders use 6–12 or 7–12 style names (treated as one bucket)."""
    return bool(
        re.search(r"\b6[\s_\-]*12\s*m?", part)
        or re.search(r"\b7[\s_\-]*12\s*m?", part)
        or re.search(r"\b6[\s_\-]*12\s*mo", part)
        or re.search(r"\b7[\s_\-]*12\s*mo", part)
        or "6-12" in part
        or "7-12" in part
        or "6_12" in part
        or "7_12" in part
    )


def _matches_7_8_folded_into_7_12(part: str) -> bool:
    """Some datasets only label a 7–8 month slice — we fold that into the same third tier as 7–12."""
    return bool(
        re.search(r"\b7[\s_\-]*8\s*m?", part)
        or re.search(r"\b7[\s_\-]*8\s*mo", part)
        or "7-8" in part
        or "7_8" in part
    )


def _matches_7_12_tier(part: str) -> bool:
    """Combined rule: any naming style that means ‘oldest infant bucket’ in this project."""
    return _matches_6_12_or_7_12_alias(part) or _matches_7_8_folded_into_7_12(part)
