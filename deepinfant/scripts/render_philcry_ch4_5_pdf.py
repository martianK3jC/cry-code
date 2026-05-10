#!/usr/bin/env python3
"""
Render PhilCry Chapter 4–5 manuscript (.md) to PDF.

The former default path ``deepinfant/docs/PhilCry_Chapter4_5_CRITICAL_REVISION.md``
was removed from the repo. Set the manuscript explicitly:

  PHILCRY_CH45_MD=/path/to/PhilCry_Chapter4_5_CRITICAL_REVISION.md \\
    python scripts/render_philcry_ch4_5_pdf.py

Output (default):  deepinfant/export/PhilCry_Chapter4_5.pdf
Override: PHILCRY_CH45_PDF_OUT=/path/to/out.pdf

Optional mirror copy: PHILCRY_CH4_5_PDF_MIRROR=/path/to/file.pdf

Uses fpdf2 with bundled DejaVu for UTF-8 (tables, arrows, typographic quotes).
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

from fpdf import FPDF

REPO_ROOT = Path(__file__).resolve().parents[1]
_md_env = os.environ.get("PHILCRY_CH45_MD", "").strip()
MD_PATH = (
    Path(_md_env).expanduser()
    if _md_env
    else REPO_ROOT / "docs" / "PhilCry_Chapter4_5_CRITICAL_REVISION.md"
)
_out_env = os.environ.get("PHILCRY_CH45_PDF_OUT", "").strip()
OUT_REPO = (
    Path(_out_env).expanduser()
    if _out_env
    else REPO_ROOT / "export" / "PhilCry_Chapter4_5.pdf"
)

CURSOR_FALLBACK = Path(
    "/home/rogineceniza/.config/Cursor/User/workspaceStorage/"
    "8ccddeaeb1f793d732e628d5add7bd95/pdfs/e3bcbd29-8305-4e9e-8c27-cee2dac01938/"
    "PhilCry_Chapter4_5.pdf"
)


def _dejavu_paths() -> tuple[Path, Path]:
    """(regular, bold) DejaVu TTF paths."""
    import fpdf

    bundled = Path(fpdf.__file__).parent / "font" / "DejaVuSans.ttf"
    candidates_reg = [
        bundled,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
    ]
    candidates_bold = [
        bundled.parent / "DejaVuSans-Bold.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"),
    ]
    reg = next((p for p in candidates_reg if p.is_file()), None)
    bold = next((p for p in candidates_bold if p.is_file()), None)
    if not reg:
        raise FileNotFoundError(
            "DejaVuSans.ttf not found. Install fonts-dejavu-core (Debian/Ubuntu)."
        )
    if not bold:
        bold = reg
    return reg, bold


def _strip_md_inline(s: str) -> str:
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    return s


def _flush_table_pdf(pdf: FPDF, rows: list[str]) -> None:
    if not rows:
        return
    pdf.set_font("DejaVu", "", 8)
    pdf.ln(2)
    for row in rows:
        line = row.strip()
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        cells = [c.strip() for c in line.split("|")]
        pdf.multi_cell(pdf.epw, 4, "  ".join(cells))
    pdf.ln(2)
    pdf.set_font("DejaVu", "", 10)


def render_markdown_to_pdf(md_text: str, pdf: FPDF) -> None:
    lines = md_text.splitlines()
    table_buf: list[str] = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()

        if table_buf:
            if line.startswith("|"):
                table_buf.append(line)
                i += 1
                continue
            _flush_table_pdf(pdf, table_buf)
            table_buf = []
            continue

        if line.startswith("|"):
            table_buf.append(line)
            i += 1
            continue

        if re.match(r"^---+\s*$", line):
            i += 1
            continue

        if line.startswith("# "):
            pdf.ln(3)
            pdf.set_font("DejaVu", "B", 15)
            pdf.multi_cell(pdf.epw, 8, _strip_md_inline(line[2:].strip()))
            i += 1
            continue

        if line.startswith("## "):
            pdf.ln(3)
            pdf.set_font("DejaVu", "B", 12)
            pdf.multi_cell(pdf.epw, 7, _strip_md_inline(line[3:].strip()))
            pdf.set_font("DejaVu", "", 10)
            i += 1
            continue

        if line.startswith("### "):
            pdf.ln(2)
            pdf.set_font("DejaVu", "B", 11)
            pdf.multi_cell(pdf.epw, 6, _strip_md_inline(line[4:].strip()))
            pdf.set_font("DejaVu", "", 10)
            i += 1
            continue

        if line.startswith("#### "):
            pdf.ln(2)
            pdf.set_font("DejaVu", "B", 10)
            pdf.multi_cell(pdf.epw, 5, _strip_md_inline(line[5:].strip()))
            pdf.set_font("DejaVu", "", 10)
            i += 1
            continue

        if not line.strip():
            pdf.ln(2)
            i += 1
            continue

        # skip markdown table separator e.g. |---|---|
        if re.match(r"^\|?[\s\-:|]+\|?$", line):
            i += 1
            continue

        body = _strip_md_inline(line)
        # bullet / numbered
        if body.lstrip().startswith(("- ", "* ", "1. ", "2. ", "3. ", "4. ")):
            pdf.set_font("DejaVu", "", 10)

        pdf.multi_cell(pdf.epw, 5, body)
        i += 1

    if table_buf:
        _flush_table_pdf(pdf, table_buf)


def output_paths() -> list[Path]:
    paths = [OUT_REPO]
    env = os.environ.get("PHILCRY_CH4_5_PDF_MIRROR", "").strip()
    if env:
        paths.append(Path(env))
    elif CURSOR_FALLBACK.parent.is_dir():
        paths.append(CURSOR_FALLBACK)
    return paths


def main() -> None:
    if not MD_PATH.is_file():
        print(
            "Missing manuscript.\n"
            f"  Looked for: {MD_PATH}\n"
            "  The deepinfant/docs/ tree was removed from this repo.\n"
            "  Set PHILCRY_CH45_MD to your .md path, e.g.:\n"
            "    PHILCRY_CH45_MD=/path/to/PhilCry_Chapter4_5_CRITICAL_REVISION.md "
            "python scripts/render_philcry_ch4_5_pdf.py",
            file=sys.stderr,
        )
        raise SystemExit(1)

    ttf_reg, ttf_bold = _dejavu_paths()
    md_text = MD_PATH.read_text(encoding="utf-8")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()
    pdf.add_font("DejaVu", "", str(ttf_reg))
    pdf.add_font("DejaVu", "B", str(ttf_bold))
    pdf.set_font("DejaVu", "B", 14)
    pdf.multi_cell(pdf.epw, 8, "PhilCry — Chapters 4 & 5 (from CRITICAL_REVISION.md)")
    pdf.ln(2)
    pdf.set_font("DejaVu", "", 9)
    pdf.multi_cell(
        pdf.epw,
        4,
        f"Generated from: {MD_PATH} — keep thesis numbers in sync after "
        "run_pipeline.py or manual edits.",
    )
    pdf.ln(3)
    pdf.set_font("DejaVu", "", 10)

    render_markdown_to_pdf(md_text, pdf)

    pdf.output(str(OUT_REPO))
    print(f"Wrote {OUT_REPO}")

    for extra in output_paths()[1:]:
        extra.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_REPO, extra)
        print(f"Copied to {extra}")


if __name__ == "__main__":
    main()
