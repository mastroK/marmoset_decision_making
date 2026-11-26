"""Source Data recorder (Nature Portfolio "Source Data" requirement).

Every plotting function calls `record(out_path, df, ...)` with the data
frame it actually draws (one row per plotted point: a session, an animal,
a bin or a trial-history code). The recorder writes that frame as a CSV to
`outputs/source_data/<FigureDir>/<panel>[__<suffix>].csv`, mirroring the
figure path, so the notebooks need no changes. `build_workbook()` then
assembles every CSV into `outputs/Source_Data.xlsx`, one sheet per panel
plus an Index sheet, which is the file submitted with the manuscript.

Design: CSV first, workbook second, so that (a) re-running one notebook
refreshes only its own panels, (b) the per-panel files are diffable in
git, and (c) a failed workbook build never loses data.
"""

import os
import glob
import pandas as pd

_SOURCE_DIR_NAME = "source_data"

# Internal cohort names that must not reach reviewer-facing files (26 Nov 2026).
# The pipeline keys the mice tested for this study as "mouse_pt2026"; Source Data
# shows the manuscript's names instead.
_PUBLIC_NAMES = [("mouse_pt2026", "mouse_this_study"), ("PT2026", "mice tested for this study")]


def public_text(x):
    """Replace internal cohort names in a string with the manuscript's names."""
    if not isinstance(x, str):
        return x
    for old, new in _PUBLIC_NAMES:
        x = x.replace(old, new)
    return x


def public_frame(df):
    """Apply `public_text` to every string cell and column name of a data frame."""
    df = df.rename(columns=public_text)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(public_text)
    return df
_MAX_SHEET = 31  # Excel sheet-name limit


def _outputs_root(out_path):
    """Find the `outputs/` directory that `out_path` lives under."""
    p = os.path.abspath(out_path)
    while True:
        head, tail = os.path.split(p)
        if tail == "outputs" or head == p:
            return p if tail == "outputs" else None
        p = head


def _target_csv(out_path, suffix=None):
    out_path = os.path.abspath(out_path)
    root = _outputs_root(out_path)
    if root is None:
        raise ValueError(f"source_data.record: {out_path} is not under an outputs/ directory")
    rel = os.path.relpath(out_path, os.path.join(root, "figures"))  # e.g. Fig3/late_accuracy.svg
    rel_dir, fname = os.path.split(rel)
    base = os.path.splitext(fname)[0]
    if suffix:
        base = f"{base}__{suffix}"
    return os.path.join(root, _SOURCE_DIR_NAME, rel_dir, base + ".csv")


def record(out_path, df, suffix=None, note=None, columns=None):
    """Write the plotted data frame for the panel saved at `out_path`.

    out_path : the figure file the panel is saved to (used only to derive
               the Source Data path and sheet name).
    df       : pandas DataFrame or Series; one row per plotted point.
    suffix   : distinguishes several data frames for one panel
               (e.g. "sessions" vs "animal_means").
    note     : one line describing the unit of observation / what the
               columns are; written as the first line of the CSV as a
               comment and copied to the workbook's Index sheet.
    columns  : optional subset / order of columns to write.
    Returns the CSV path. Never raises on an empty frame (writes header only).
    """
    if df is None:
        return None
    if isinstance(df, pd.Series):
        df = df.reset_index()
    if isinstance(df, dict):
        df = pd.DataFrame(df)
    if columns is not None:
        cols = [c for c in columns if c in df.columns]
        df = df[cols]
    df = public_frame(df)
    note = public_text(note)
    target = _target_csv(out_path, suffix)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as f:
        if note:
            f.write(f"# {note}\n")
        df.to_csv(f, index=False)
    return target


def _sheet_name(rel_csv, ordinal):
    """'<Figure>_<NN>_<panel>' cut from the end to Excel's 31-character
    limit, e.g. 'Fig1_07_reengagement_across_blo'. The two-digit ordinal
    (order within the figure) keeps names unique after truncation; the
    full panel file name is written in row 1 of the sheet and in Index."""
    parts = rel_csv.replace("\\", "/").split("/")
    fig = parts[0]
    stub = os.path.splitext("_".join(parts[1:]))[0]
    for ch in '[]:*?/\\':
        stub = stub.replace(ch, "_")
    return f"{fig}_{ordinal:02d}_{stub}"[:_MAX_SHEET]


def build_workbook(outputs_root, workbook_name="Source_Data.xlsx", include=None):
    """Assemble outputs/source_data/**/*.csv into outputs/<workbook_name>.

    include : optional list of figure-directory names to include (default all).
    Returns (workbook_path, index DataFrame).
    """
    src_dir = os.path.join(outputs_root, _SOURCE_DIR_NAME)
    csvs = sorted(glob.glob(os.path.join(src_dir, "**", "*.csv"), recursive=True))
    if include is not None:
        csvs = [c for c in csvs if os.path.relpath(c, src_dir).split(os.sep)[0] in include]
    rows = []
    wb_path = os.path.join(outputs_root, workbook_name)
    used = set()
    counters = {}
    with pd.ExcelWriter(wb_path, engine="openpyxl") as xw:
        pd.DataFrame({"placeholder": []}).to_excel(xw, sheet_name="Index", index=False)
        for c in csvs:
            rel = os.path.relpath(c, src_dir)
            note = ""
            with open(c, encoding="utf-8") as f:
                first = f.readline()
                if first.startswith("# "):
                    note = first[2:].strip()
            df = pd.read_csv(c, comment="#")
            fig = rel.split(os.sep)[0]
            counters[fig] = counters.get(fig, 0) + 1
            sheet = _sheet_name(rel, counters[fig])
            used.add(sheet)
            df.to_excel(xw, sheet_name=sheet, index=False, startrow=1)
            ws = xw.sheets[sheet]
            ws.cell(row=1, column=1, value=f"{rel}: {note}" if note else rel)
            rows.append({"sheet": sheet, "figure": rel.split(os.sep)[0], "panel_file": rel,
                         "description": note, "n_rows": len(df), "columns": ", ".join(map(str, df.columns))})
        index = pd.DataFrame(rows)
        index.to_excel(xw, sheet_name="Index", index=False)
    return wb_path, index
