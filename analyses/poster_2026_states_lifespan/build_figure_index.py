"""Assemble FIGURE_INDEX.md from the per-part manifest_*.json files.

Run after the section builders:  python3 build_figure_index.py
Each manifest has {"figures": [{file, id, title, description, data_sources, key_numbers,
caveats, size_in}], "scripts": [...], "not_built": [...], "notes": "..."}.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SECTIONS = [
    ("section1_marmoset", "Section 1 — Marmoset decision-making states"),
    ("section2_mouse", "Section 2 — The same classifier applied to mice"),
    ("section3_lifespan", "Section 3 — States across the mouse lifespan"),
]


def load_manifests(section_dir: Path):
    figs, scripts, not_built, notes = [], [], [], []
    for mf in sorted(section_dir.glob("manifest*.json")):
        try:
            m = json.loads(mf.read_text())
        except Exception as exc:  # noqa: BLE001
            notes.append(f"{mf.name}: could not parse ({exc})")
            continue
        figs += m.get("figures", [])
        scripts += m.get("scripts", [])
        not_built += m.get("not_built", [])
        if m.get("notes"):
            notes.append(f"{mf.name}: {m['notes']}")
    # de-duplicate by id, keeping the last (fix-pass) entry
    by_id = {}
    for f in figs:
        by_id[f.get("id") or f.get("file")] = f
    figs = sorted(by_id.values(), key=lambda f: f.get("id", ""))
    return figs, sorted(set(scripts)), not_built, notes


def rel(p: str) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:  # noqa: BLE001
        return p


def main() -> None:
    lines = ["# Poster figure index", "",
             "All figures are SVG with text kept as text (Arial). Sizes are poster-native: place at 100 % on a 48 × 36 in poster "
             "(smallest text ≈ 18 pt). A `.png` preview sits next to every SVG. Palette and type scale: `poster_style.py`. "
             "Spec: `FIGURE_SPEC.md`.", ""]
    for sec_dir, sec_title in SECTIONS:
        d = ROOT / sec_dir
        if not d.exists():
            continue
        figs, scripts, not_built, notes = load_manifests(d)
        lines += [f"## {sec_title}", ""]
        if scripts:
            lines += ["Scripts: " + ", ".join(f"`{rel(s)}`" for s in scripts), ""]
        for f in figs:
            exists = Path(f["file"]).exists()
            flag = "" if exists else "  **(file missing)**"
            lines += [f"### {f.get('id', '')} — {f.get('title', '')}{flag}",
                      f"`{rel(f['file'])}`  ({f.get('size_in', '?')})", "",
                      f.get("description", ""), ""]
            if f.get("data_sources"):
                lines += ["Data: " + "; ".join(f"`{rel(s)}`" for s in f["data_sources"]), ""]
            if f.get("key_numbers"):
                lines += ["Key numbers:"] + [f"- {k}" for k in f["key_numbers"]] + [""]
            if f.get("caveats"):
                lines += ["Caveats:"] + [f"- {c}" for c in f["caveats"]] + [""]
        if not_built:
            lines += ["Not built:"] + [f"- {n}" for n in not_built] + [""]
        if notes:
            lines += ["Builder notes:"] + [f"- {n}" for n in notes] + [""]
    (ROOT / "FIGURE_INDEX.md").write_text("\n".join(lines))
    print("wrote", ROOT / "FIGURE_INDEX.md")


if __name__ == "__main__":
    main()
