#!/usr/bin/env python3
"""Assemble outputs/Source_Data.xlsx from the per-panel CSVs that the plotting
functions write to outputs/source_data/ (see src/io/source_data.py).

Usage: python build_source_data.py [FigDir ...]
With no arguments every figure directory is included, except archived ones
(names starting with "_", e.g. _archived_rule_based_2026-11-04, which holds the
superseded rule-based Figs 6-9 and Supp Fig 4); with arguments only those
(e.g. `python build_source_data.py Fig1 Fig2 SuppFig1`).
Run after `run_all.sh` (or after re-executing any figure notebook)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from src.io.source_data import build_workbook  # noqa: E402

if __name__ == "__main__":
    include = sys.argv[1:]
    if not include:   # every top-level figure directory, skipping archives
        src_dir = os.path.join(HERE, "outputs", "source_data")
        include = sorted(d for d in os.listdir(src_dir)
                         if os.path.isdir(os.path.join(src_dir, d)) and not d.startswith("_"))
    path, index = build_workbook(os.path.join(HERE, "outputs"), include=include)
    print(f"wrote {path}: {len(index)} sheets")
    print(index.groupby("figure")["sheet"].count().to_string())
