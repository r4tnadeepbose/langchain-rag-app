"""
Structured-data helper for accurate answers over CSV/Excel files.

For questions about tabular files, we compute facts directly with pandas
(row count, columns, sample rows, basic stats) instead of relying only on
retrieved chunks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import DATA_DIR


TABULAR_EXTS = {".csv", ".xlsx", ".xls"}


def list_tabular_files(data_dir: Path = DATA_DIR) -> List[Path]:
    if not data_dir.exists():
        return []
    return sorted([p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in TABULAR_EXTS])


def _match_files(question: str, files: List[Path]) -> List[Path]:
    q = question.lower()
    matches = []
    for p in files:
        name = p.name.lower()
        stem = p.stem.lower()
        if name in q or stem in q:
            matches.append(p)
    # common typo/keywords
    if not matches:
        if "state" in q:
            matches.extend([p for p in files if "state" in p.name.lower()])
        if "tip" in q:
            matches.extend([p for p in files if "tip" in p.name.lower()])
        if "product" in q or "excel" in q:
            matches.extend([p for p in files if p.suffix.lower() in {".xlsx", ".xls"} or "product" in p.name.lower()])
        if "csv" in q:
            matches.extend([p for p in files if p.suffix.lower() == ".csv"])
    # de-dup
    seen = set()
    out = []
    for p in matches:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def _df_summary(df: pd.DataFrame, name: str, max_rows: int = 10) -> str:
    # Drop fully-empty unnamed columns (common in messy CSV exports)
    drop_cols = [c for c in df.columns if str(c).startswith("Unnamed") and df[c].isna().all()]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    cols = [str(c) for c in df.columns]
    lines = [f"File: {name}", f"Rows: {len(df)}", f"Columns ({len(cols)}): {cols}"]
    lines.append("Sample rows:")
    lines.append(df.head(max_rows).fillna("").to_string(index=False))
    # basic numeric stats
    num = df.select_dtypes(include="number")
    if not num.empty:
        lines.append("Numeric summary:")
        lines.append(num.describe().round(3).fillna("").to_string())
    return "\n".join(lines)


def build_structured_context(question: str, data_dir: Path = DATA_DIR) -> str:
    files = list_tabular_files(data_dir)
    if not files:
        return ""
    matched = _match_files(question, files)
    # if user asked generally about csv/excel/data, include all tabular files
    q = question.lower()
    if not matched and any(w in q for w in ["csv", "excel", "spreadsheet", "table", "rows", "columns", "dataset", "data"]):
        matched = files
    if not matched:
        return ""

    parts: List[str] = []
    for p in matched[:3]:
        try:
            if p.suffix.lower() == ".csv":
                df = pd.read_csv(p)
            else:
                df = pd.read_excel(p)
            parts.append(_df_summary(df, p.name))
        except Exception as e:
            parts.append(f"File: {p.name}\nError reading file: {e}")
    return "\n\n".join(parts)
