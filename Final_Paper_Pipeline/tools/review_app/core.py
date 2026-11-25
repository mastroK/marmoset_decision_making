"""Data side of the figure-review app: which notebook cell draws each panel, the
plotting functions it calls, the values-file keys it writes, the draft legends, the
manuscript text (tracked changes accepted) and the reviewer comments with their
locations. Read-only except for the explicit save helpers at the bottom."""
import ast, difflib, json, re, shutil, time
from pathlib import Path

APP = Path(__file__).resolve().parent
PIPE = APP.parents[1]                                  # Final_Paper_Pipeline/
NB_DIR, FIG_DIR, MAN_DIR = PIPE / "notebooks", PIPE / "outputs" / "figures", PIPE / "outputs" / "values_manifests"
SETTINGS = json.loads((APP / "local_settings.json").read_text()) if (APP / "local_settings.json").exists() else {}
FIGURES = ["Fig1", "Fig2", "Fig3", "Fig4", "Fig5", "Fig6", "Fig7", "Fig8_3cond", "Fig9",
           "SuppFig1", "SuppFig2", "SuppFig3", "SuppFig4", "SuppFig5"]
SESSION_STAMP = time.strftime("%Y%m%d-%H%M%S")
BACKUPS = APP / ".backups" / SESSION_STAMP
EDITABLE = [PIPE / "src" / "plotting", PIPE / "config.yaml"]


def legend_name(fig):
    m = re.match(r"(Supp)?Fig(\d+)", fig)
    return ("Supplementary Figure " if m.group(1) else "Figure ") + m.group(2)


# ------------------------------------------------------------------ notebooks and panels
def code_cells(fig):
    nb = json.loads((NB_DIR / f"{fig}.ipynb").read_text())
    return [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]


def plotting_aliases(cells):
    alias = {}
    for _, src in cells:
        for m in re.finditer(r"from\s+src\.plotting\s+import\s+([^\n]+)", src):
            for part in m.group(1).replace("(", "").replace(")", "").split(","):
                bits = part.strip().split(" as ")
                name = bits[0].strip()
                if name and name != "style" and re.match(r"^\w+$", name):
                    alias[(bits[1] if len(bits) > 1 else name).strip()] = name
        for m in re.finditer(r"import\s+src\.plotting\.(\w+)\s+as\s+(\w+)", src):
            alias[m.group(2)] = m.group(1)
    return alias


def panel_letter(stem):
    for pat in (r"^Fig\d+([a-h])_", r"^(?:Supp)?Fig\d+_([a-h])_", r"^panel_([a-h])_", r"(?:^|_)([a-h])_"):
        m = re.search(pat, stem)
        if m:
            return m.group(1)
    return None


def panels(fig):
    cells = code_cells(fig)
    out = []
    d = FIG_DIR / fig
    for svg in sorted(p.name for p in d.glob("*.svg")) if d.is_dir() else []:
        stem = svg[:-4]
        keys = [stem] + ([stem.split("_", 1)[1]] if "_" in stem else [])
        cell = next((ci for k in keys for ci, (i, s) in enumerate(cells) if f'"{k}"' in s or f"'{k}'" in s or k in s), None)
        out.append({"svg": svg, "stem": stem, "letter": panel_letter(stem), "cell": cell})
    return out


def function_source(module, func):
    path = PIPE / "src" / "plotting" / f"{module}.py"
    if not path.exists():
        return None
    text = path.read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == func:
            return {"module": module, "func": func, "path": str(path.relative_to(PIPE)),
                    "start": node.lineno, "end": node.end_lineno}
    return None


def manifest(fig):
    p = MAN_DIR / f"{fig}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def panel_detail(fig, svg):
    cells = code_cells(fig)
    p = next(x for x in panels(fig) if x["svg"] == svg)
    det = {**p, "fig": fig, "legend_figure": legend_name(fig), "cell_source": None, "functions": [], "values": {}}
    if p["cell"] is not None:
        _, src = cells[p["cell"]]
        det["cell_source"] = src
        alias = plotting_aliases(cells)
        seen = set()
        for a, mod in alias.items():
            for m in re.finditer(rf"\b{re.escape(a)}\.(\w+)\(", src):
                if (mod, m.group(1)) not in seen:
                    seen.add((mod, m.group(1)))
                    f = function_source(mod, m.group(1))
                    if f:
                        det["functions"].append(f)
        man = manifest(fig)
        for k in dict.fromkeys(re.findall(r"manifest\[\s*[\"']([^\"']+)[\"']\s*\]", src)):
            if k in man:
                det["values"][k] = man[k]
    return det


# ------------------------------------------------------------------ legends (draft markdown)
def legends():
    out = {}
    for f in SETTINGS.get("legends_md", []):
        p = Path(f)
        if not p.exists():
            continue
        cur = None
        for line in p.read_text().splitlines():
            m = re.match(r"^## ((?:Supplementary )?Figure \d+)\s*$", line)
            if m:
                cur = m.group(1); out[cur] = []
            elif line.startswith("## ") or line.startswith("# "):
                cur = None
            elif cur is not None:
                out[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


# ------------------------------------------------------------------ manuscript (tracked changes accepted)
TOP = ["Abstract", "Introduction", "Results", "Discussion", "Main Figures", "Supplementary Figures", "Methods",
       "Data availability", "References"]


def _accepted_text(p):
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    parts = []
    for t in p._p.iter(W + "t"):
        anc, deleted = t.getparent(), False
        while anc is not None and anc is not p._p:
            if anc.tag == W + "del":
                deleted = True; break
            anc = anc.getparent()
        if not deleted:
            parts.append(t.text or "")
    return "".join(parts).strip()


def manuscript():
    from docx import Document
    path = SETTINGS.get("manuscript_docx")
    if not path or not Path(path).exists():
        return []
    doc = Document(path)
    out, sec, sub, fig, n_in = [], "Title page", None, None, 0
    for i, p in enumerate(doc.paragraphs):
        t = _accepted_text(p)
        if not t:
            continue
        if t in TOP:
            sec, sub, fig, n_in = t, None, None, 0
            out.append({"idx": i, "kind": "heading", "text": t, "section": sec, "label": t}); continue
        if sec == "References":
            break
        mfig = re.match(r"^((?:Supplementary )?Figure \d+)$", t)
        if mfig and sec in ("Main Figures", "Supplementary Figures"):
            fig, sub, n_in = mfig.group(1), None, 0
            out.append({"idx": i, "kind": "heading", "text": t, "section": sec, "figure": fig, "label": f"{fig} legend"}); continue
        if sec in ("Methods", "Discussion", "Results") and len(t) < 70 and not t.rstrip().endswith(".") and "=" not in t and t[0].isupper():
            sub, n_in = t, 0
            out.append({"idx": i, "kind": "heading", "text": t, "section": sec, "label": f"{sec} › {t}"}); continue
        n_in += 1
        panel = None
        if fig:
            mp = re.match(r"^([a-h])(?:[-–][a-h])?[,.]\s", t)
            panel = mp.group(1) if mp else None
        label = (f"{fig} legend" + (f", panel {panel}" if panel else "")) if fig else \
                (f"{sec} › {sub} ¶{n_in}" if sub else f"{sec} ¶{n_in}")
        out.append({"idx": i, "kind": "para", "text": t, "section": sec, "subsection": sub, "figure": fig,
                    "panel": panel, "label": label})
    return out


# ------------------------------------------------------------------ reviewer comments and their locations
def _tracker(name, default):
    p = Path(SETTINGS.get("tracker_data", "")) / name
    return json.loads(p.read_text()) if p.exists() else default


def comments():
    items = _tracker("items.json", {"items": []})["items"]
    resp = _tracker("responses.json", {}); ch = _tracker("response_changes.json", {})
    return [{"id": x["id"], "numbering": x.get("numbering"), "gist": x.get("gist"), "verbatim": x.get("verbatim"),
             "category": x.get("category"), "progress": x.get("progress"),
             "response": (resp.get(x["id"]) or {}).get("text", ""), "changes": ch.get(x["id"], [])} for x in items]


FIG_RE = re.compile(r"(Supp(?:lementary)?\.?\s*Fig(?:ure)?\.?|Fig(?:ure)?\.?)\s*(\d+)\s*([a-h](?![a-z]))?", re.I)


def _fig_refs(text):
    refs = []
    for m in FIG_RE.finditer(text or ""):
        supp = m.group(1).lower().startswith("supp")
        refs.append(((("Supplementary Figure " if supp else "Figure ") + m.group(2)), (m.group(3) or "").lower() or None))
    return refs


def propose_locations(min_score=0.12, top=3):
    """Proposed comment -> manuscript links from (1) the tracker's 'where' fields,
    (2) figure mentions in the comment, (3) text similarity. All marked 'proposed'."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    paras = [p for p in manuscript() if p["kind"] == "para"]
    if not paras:
        return {}
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    P = vec.fit_transform([p["text"] for p in paras])
    out = {}
    for c in comments():
        locs = []
        def add(p, source, score=None):
            if not any(l["idx"] == p["idx"] for l in locs):
                locs.append({"idx": p["idx"], "label": p["label"], "figure": p.get("figure"), "panel": p.get("panel"),
                             "anchor": p["text"][:160],
                             "source": source,
                             "score": None if score is None else round(float(score), 3), "status": "proposed"})
        if c["id"].startswith("ED-"):
            out[c["id"]] = {"general": True, "locations": []}; continue
        text = " ".join(filter(None, [c["verbatim"], c["gist"]]))
        q = vec.transform([text])
        sims = (P @ q.T).toarray().ravel()
        for ch in c["changes"]:                                     # (1) tracker 'where'
            where = ch.get("where", "")
            sec = next((s for s in TOP if where.lower().startswith(s.lower())), None)
            figs = _fig_refs(where)
            cand = [k for k, p in enumerate(paras) if (sec and p["section"] == sec) or
                    any(p["figure"] == f and (pl is None or p["panel"] == pl) for f, pl in figs)]
            if cand:
                qq = vec.transform([ch.get("text", "") + " " + where])
                s2 = (P[cand] @ qq.T).toarray().ravel()
                add(paras[cand[int(s2.argmax())]], f"tracker: {where}", s2.max())
        for f, pl in _fig_refs(c["verbatim"]):                      # (2) figure mentions
            hit = [p for p in paras if p["figure"] == f and (pl is None or p["panel"] == pl)]
            if hit:
                add(hit[0], f"mentions {f}{(' ' + pl) if pl else ''}")
        for k in sims.argsort()[::-1][:top]:                         # (3) similarity
            if sims[k] >= min_score:
                add(paras[k], "text similarity", sims[k])
        out[c["id"]] = {"general": False, "locations": locs}
    return out


def locations_path():
    return Path(SETTINGS.get("tracker_data", APP)) / "comment_locations.json"


def reanchor(loc, paras=None):
    """Keep links on their paragraph when the manuscript is edited: each link stores
    the start of its paragraph's text ('anchor'); if the paragraph at its index no
    longer starts that way, the best-matching paragraph is used instead (or the link
    is marked 'lost' if nothing matches well). Returns True if anything changed."""
    paras = [p for p in (paras or manuscript()) if p["kind"] == "para"]
    by_idx = {p["idx"]: p for p in paras}
    changed = False
    for e in loc.values():
        for l in e.get("locations", []):
            cur = by_idx.get(l["idx"])
            if not l.get("anchor"):
                if cur:
                    l["anchor"] = cur["text"][:160]; changed = True
                continue
            a = l["anchor"]
            if cur and cur["text"][:80] == a[:80]:
                continue
            best, score = None, 0.0
            for p in paras:
                r = difflib.SequenceMatcher(None, a, p["text"][:len(a)]).quick_ratio()
                if r > score - 1e-9 and r >= 0.6:
                    r = difflib.SequenceMatcher(None, a, p["text"][:len(a)]).ratio()
                    if r > score:
                        best, score = p, r
            if best is not None and score >= 0.6:
                l.update(idx=best["idx"], label=best["label"], figure=best.get("figure"), panel=best.get("panel"),
                         anchor=best["text"][:160])
                if l.get("status") == "lost":
                    l["status"] = l.get("status_before_lost", "proposed")
            elif l.get("status") != "lost":
                l["status_before_lost"] = l.get("status"); l["status"] = "lost"
            changed = True
    return changed


def load_locations():
    p = locations_path()
    if p.exists():
        loc = json.loads(p.read_text())
        if reanchor(loc):
            save_locations(loc)
        return loc
    loc = propose_locations()
    save_locations(loc)
    return loc


def save_locations(loc):
    p = locations_path()
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(loc, indent=1)); tmp.replace(p)


# ------------------------------------------------------------------ editing (with backups)
def _check_editable(path):
    path = Path(path).resolve()
    if not any(path == e or e in path.parents for e in EDITABLE) and path.parent != NB_DIR:
        raise PermissionError(f"not editable here: {path}")
    return path


def backup(path):
    path = Path(path).resolve()
    dst = BACKUPS / path.relative_to(PIPE)
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, dst)


def write_file(rel, text):
    path = _check_editable(PIPE / rel)
    backup(path); path.write_text(text)


def write_cell(fig, code_index, source):
    path = NB_DIR / f"{fig}.ipynb"
    backup(path)
    nb = json.loads(path.read_text())
    i = code_cells(fig)[code_index][0]
    nb["cells"][i]["source"] = source.splitlines(keepends=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


def changes():
    out = []
    for b in sorted(BACKUPS.rglob("*")) if BACKUPS.exists() else []:
        if b.is_file():
            rel = b.relative_to(BACKUPS); cur = PIPE / rel
            if rel.suffix == ".ipynb":
                old = "\n\n".join(s for _, s in _cells_from(b)); new = "\n\n".join(s for _, s in _cells_from(cur))
            else:
                old, new = b.read_text(), cur.read_text()
            diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"before/{rel}", f"now/{rel}"))
            if diff:
                out.append({"path": str(rel), "diff": diff})
    return out


def _cells_from(path):
    nb = json.loads(Path(path).read_text())
    return [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]


def numeric_diff(a, b, path="", out=None, tol=1e-9):
    """Leaves whose numbers changed between two values files (runtime fields ignored)."""
    out = [] if out is None else out
    if "runtime" in path:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                out.append({"path": f"{path}.{k}", "before": "absent" if k not in a else "present",
                            "after": "absent" if k not in b else "present"})
            else:
                numeric_diff(a[k], b[k], f"{path}.{k}", out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": path, "before": f"{len(a)} items", "after": f"{len(b)} items"})
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                numeric_diff(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > tol * max(1.0, abs(a)):
            out.append({"path": path, "before": a, "after": b})
    elif a != b and not (isinstance(a, str) and isinstance(b, str)):
        out.append({"path": path, "before": str(a)[:80], "after": str(b)[:80]})
    return out
