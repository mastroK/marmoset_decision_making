"""Lay out each figure's panels on letter pages and write, into that figure's folder, a PDF and (for pages that
reproduce a submitted page) an editable SVG master: Illustrator opens the SVG with live text, whereas Chrome's PDF
reaches Illustrator with the text as outlines.

Every panel is the pipeline's own SVG, placed at its physical (print) size. Matplotlib writes the SVGs with
svg.fonttype "none", so all text stays text: the PDF opens in Illustrator with live, editable text (Arial) and
one group per panel, ready to rearrange.

Layouts are JSON files in tools/figure_layouts/ (one per figure):
    {"title": "Figure 6", "out": "Fig6/Figure6_layout.pdf",
     "pages": [{"rows": [[["a", "Fig6/panel_a_example_session.svg"]], ...],
                "row_gap": 0.3, "col_gap": 0.35}]}
Panel paths and "out" are relative to outputs/figures/. A row item may carry a third value, an extra left
offset in inches. Instead of "pages", a layout may give "panels": [[letter, path], ...] in reading order, and the
panels are packed into rows and pages automatically (PAGE_W wide, MAX_BOTTOM deep). A path of the form
"placeholder:<w>x<h>:<text>" draws a dashed box of that size (inches) for a panel that is not made by the pipeline
(schematics, photographs), to be replaced in Illustrator.

Usage, from Final_Paper_Pipeline/:
    python tools/compose_figure_pages.py                 # every layout
    python tools/compose_figure_pages.py Fig6 SuppFig4   # named layouts only
    python tools/compose_figure_pages.py Fig6 --png DIR  # also write 150-dpi PNG previews into DIR
Needs Google Chrome (headless print to PDF).
"""
import base64, glob, json, os, re, subprocess, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_ROOT = os.path.join(ROOT, "outputs", "figures")
LAYOUT_DIR = os.path.join(ROOT, "tools", "figure_layouts")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
LEFT, TOP = 0.55, 0.95          # first panel's top-left (inches); the title sits above
LETTER_DX, LETTER_DY = -0.22, -0.06
MAX_BOTTOM = 10.6               # content below this runs off the 11-inch page
PAGE_W = 7.55                   # usable width from LEFT (inches)


def svg_transparent(path):
    """Panel SVG text with matplotlib's white figure background removed (the patch_1 rectangle), so neighbouring
    panels can sit inside each other's empty margins without hiding content. Axes backgrounds are kept."""
    txt = open(path, encoding="utf-8").read()
    return re.sub(r'<g id="patch_1">\s*<path d="[^"]*"\s*style="fill: ?#ffffff;?[^"]*"\s*/>\s*</g>', "", txt, count=1)


def _img_src(path):
    if path.endswith(".svg"):
        return "data:image/svg+xml;base64," + base64.b64encode(svg_transparent(path).encode()).decode()
    return "file://" + path


def panel_size(rel):
    if rel.startswith("placeholder:"):
        w, h = rel.split(":")[1].split("x")
        return float(w), float(h)
    path = os.path.join(FIG_ROOT, rel)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    w, h = svg_size_in(path)
    if w > PAGE_W:   # wider than the page: scaled to fit (rescale in Illustrator once the panel is restyled)
        print(f"  note: {rel} is {w:.1f} in wide, scaled to {PAGE_W} in")
        w, h = PAGE_W, h * PAGE_W / w
    return w, h


def auto_pages(panels, row_gap=0.3, col_gap=0.3):
    """Greedy packing in reading order: fill a row up to PAGE_W, start a new page past MAX_BOTTOM."""
    pages, rows, row, x, y, row_h = [], [], [], 0.0, TOP, 0.0
    for letter, rel in panels:
        w, h = panel_size(rel)
        if row and x + w > PAGE_W:
            rows.append(row); y += row_h + row_gap; row, x, row_h = [], 0.0, 0.0
        if y + h > MAX_BOTTOM and (rows or row):
            if row:
                rows.append(row)
            pages.append({"rows": rows, "row_gap": row_gap, "col_gap": col_gap})
            rows, row, x, y, row_h = [], [], 0.0, TOP, 0.0
        row.append([letter, rel]); x += w + col_gap; row_h = max(row_h, h)
    if row:
        rows.append(row)
    if rows:
        pages.append({"rows": rows, "row_gap": row_gap, "col_gap": col_gap})
    return pages


def svg_size_in(path):
    head = open(path, encoding="utf-8").read(3000)
    w = re.search(r'<svg[^>]*\swidth="([\d.]+)(pt|px|in)?"', head, re.S)
    h = re.search(r'<svg[^>]*\sheight="([\d.]+)(pt|px|in)?"', head, re.S)
    conv = {"pt": 1 / 72, "px": 1 / 96, "in": 1.0, None: 1 / 96}
    return float(w.group(1)) * conv[w.group(2)], float(h.group(1)) * conv[h.group(2)]


def page_html_absolute(title, page):
    """Exact placement (inches from the page's top-left), e.g. to reproduce a submitted page. A .png path is a
    raster crop of submitted artwork (schematics, photographs) placed at its 300-dpi size or at a given width."""
    out = [f'<section><div class="title" style="left:{page.get("title_xy", [0.18, 0.2])[0]}in;'
           f'top:{page.get("title_xy", [0.18, 0.2])[1]}in">{title}</div>']
    bottom = 0.0
    for item in page["absolute"]:
        rel, x, y = item[1], item[2], item[3]
        path = os.path.join(FIG_ROOT, rel)
        if rel.startswith("placeholder:"):
            w, h = panel_size(rel)
            out.append(f'<div class="ph" style="left:{x:.3f}in;top:{y:.3f}in;width:{w:.3f}in;height:{h:.3f}in">'
                       f'{rel.split(":", 2)[2]}</div>')
            bottom = max(bottom, y + h)
            continue
        if rel.endswith(".png"):
            from PIL import Image
            pw, ph = Image.open(path).size
            w = item[4] if len(item) > 4 else pw / 300.0
            h = w * ph / pw
        else:
            w0, h0 = svg_size_in(path)
            crop = item[5] if len(item) > 5 and isinstance(item[5], list) else None
            if crop:   # [x, y, w, h] in the panel's own inches; item[4] = placed width of that region
                cx, cy, cw, ch = crop
                sc = (item[4] / cw) if len(item) > 4 and item[4] else 1.0
                out.append(f'<div style="position:absolute;overflow:hidden;left:{x:.3f}in;top:{y:.3f}in;'
                           f'width:{cw * sc:.3f}in;height:{ch * sc:.3f}in"><img src="{_img_src(path)}" style="left:{-cx * sc:.3f}in;'
                           f'top:{-cy * sc:.3f}in;width:{w0 * sc:.3f}in;height:{h0 * sc:.3f}in"></div>')
                bottom = max(bottom, y + ch * sc)
                continue
            w = item[4] if len(item) > 4 and item[4] else w0
            h = h0 * w / w0
        out.append(f'<img src="{_img_src(path)}" style="left:{x:.3f}in;top:{y:.3f}in;width:{w:.3f}in;height:{h:.3f}in">')
        bottom = max(bottom, y + h)
    lpt = page.get("letter_pt", 17)
    for l, x, y in page.get("letters", []):
        out.append(f'<div class="lt" style="left:{x:.3f}in;top:{y:.3f}in;font-size:{lpt}pt">{l}</div>')
    out.append("</section>")
    return "".join(out), bottom


def to_absolute(page):
    """Rows page -> absolute page with the same positions as page_html computes (placeholders and panels wider
    than the page included: a 4th/5th value gives the placed width / a placeholder label)."""
    if "absolute" in page:
        return page
    items, letters, y = [], [], TOP
    for row in page["rows"]:
        x, row_h = LEFT, 0.0
        for item in row:
            letter, rel = item[0], item[1]
            x += item[2] if len(item) > 2 else 0.0
            w, h = panel_size(rel)
            items.append([letter, rel, round(x, 3), round(y, 3), round(w, 3)])
            if letter:
                letters.append([letter, round(x + LETTER_DX, 3), round(y + LETTER_DY, 3)])
            x += w + page.get("col_gap", 0.2)
            row_h = max(row_h, h)
        y += row_h + page.get("row_gap", 0.18)
    return {"absolute": items, "letters": letters, "title_xy": [0.45, 0.35]}


def page_html(title, page):
    if "absolute" in page:
        return page_html_absolute(title, page)
    out = [f'<section><div class="title">{title}</div>']
    y = TOP
    for row in page["rows"]:
        x, row_h = LEFT, 0.0
        for item in row:
            letter, rel = item[0], item[1]
            x += item[2] if len(item) > 2 else 0.0
            w, h = panel_size(rel)
            if rel.startswith("placeholder:"):
                out.append(f'<div class="ph" style="left:{x:.3f}in;top:{y:.3f}in;width:{w:.3f}in;height:{h:.3f}in">'
                           f'{rel.split(":", 2)[2]}</div>')
            else:
                out.append(f'<img src="file://{os.path.join(FIG_ROOT, rel)}" '
                           f'style="left:{x:.3f}in;top:{y:.3f}in;width:{w:.3f}in;height:{h:.3f}in">')
            if letter:
                out.append(f'<div class="lt" style="left:{x + LETTER_DX:.3f}in;top:{y + LETTER_DY:.3f}in">{letter}</div>')
            x += w + page.get("col_gap", 0.2)
            row_h = max(row_h, h)
        y += row_h + page.get("row_gap", 0.18)
    out.append("</section>")
    return "".join(out), y - page.get("row_gap", 0.18)


CSS = """@page{size:8.5in 11in;margin:0} body{margin:0;font-family:Arial,Helvetica,sans-serif}
section{position:relative;width:8.5in;height:11in;page-break-after:always;overflow:hidden}
.title{position:absolute;left:0.45in;top:0.35in;font-weight:bold;font-size:13pt}
.lt{position:absolute;font-weight:bold;font-size:20pt;line-height:1}
img{position:absolute}
.ph{position:absolute;box-sizing:border-box;border:1px dashed #999;color:#777;font-size:8pt;display:flex;
align-items:center;justify-content:center;text-align:center;padding:6px}"""


def build(layout_path, png_dir=None):
    spec = json.load(open(layout_path))
    pages = spec["pages"] if "pages" in spec else auto_pages(spec["panels"], spec.get("row_gap", 0.3), spec.get("col_gap", 0.3))
    pages = [to_absolute(p) for p in pages]
    parts = []
    for i, p in enumerate(pages):
        title = spec["title"] + (f" ({i + 1} of {len(pages)})" if len(pages) > 1 else "")
        html, bottom = page_html(title, p)
        if bottom > MAX_BOTTOM:
            print(f"  WARNING {title}: content reaches {bottom:.2f} in (page is 11 in)")
        parts.append(html)
    out_pdf = os.path.join(FIG_ROOT, spec["out"])
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as fh:
        fh.write(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head>"
                 f"<body>{''.join(parts)}</body></html>")
        html_path = fh.name
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                    "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", f"file://{html_path}"],
                   capture_output=True, check=True)
    os.remove(html_path)
    print(f"{spec['title']}: {len(pages)} page(s) -> {os.path.relpath(out_pdf, ROOT)}")
    for i, p in enumerate(pages):
        if True:   # editable master for Illustrator, one SVG per page
            title = spec["title"] + (f" ({i + 1} of {len(pages)})" if len(pages) > 1 else "")
            out_svg = os.path.splitext(out_pdf)[0] + (f"_p{i + 1}" if len(pages) > 1 else "") + ".svg"
            open(out_svg, "w", encoding="utf-8").write(page_svg(title, p))
            print(f"   editable SVG -> {os.path.relpath(out_svg, ROOT)}")
    if png_dir:
        os.makedirs(png_dir, exist_ok=True)
        base = os.path.join(png_dir, os.path.splitext(os.path.basename(out_pdf))[0])
        for f in glob.glob(base + "-*.png"):
            os.remove(f)
        subprocess.run(["pdftoppm", "-r", "150", "-png", out_pdf, base], check=True)
    return out_pdf


# ---------------------------------------------------------------------------------------------------------------
# Editable master: one SVG per page. Illustrator opens SVG with live, editable type (the panels are written with
# svg.fonttype "none", so every label is a <text> element in Arial) and each panel as its own named group.
import base64, html as _html


def _placeholder_group(rel, name, x_in, y_in):
    w, h = panel_size(rel)
    label = _html.escape(rel.split(":", 2)[2])
    return (f'<g id="{name}"><rect x="{x_in * 72:.2f}" y="{y_in * 72:.2f}" width="{w * 72:.2f}" height="{h * 72:.2f}" '
            f'fill="none" stroke="#999" stroke-dasharray="4 3"/><text x="{(x_in + w / 2) * 72:.2f}" '
            f'y="{(y_in + h / 2) * 72:.2f}" style="font-family:Arial;font-size:8px;fill:#777" text-anchor="middle">{label}</text></g>')


def _panel_group(path, name, x_in, y_in, w_in=None, crop=None):
    txt = svg_transparent(path)
    body = txt[txt.index(">", txt.index("<svg")) + 1:txt.rindex("</svg>")]
    body = re.sub(r"<metadata>.*?</metadata>", "", body, flags=re.S)
    pre = re.sub(r"[^A-Za-z0-9]", "_", name) + "_"
    body = re.sub(r'id="([^"]+)"', lambda m: f'id="{pre}{m.group(1)}"', body)
    body = re.sub(r'url\(#([^)]+)\)', lambda m: f'url(#{pre}{m.group(1)})', body)
    body = re.sub(r'xlink:href="#([^"]+)"', lambda m: f'xlink:href="#{pre}{m.group(1)}"', body)
    w0, _ = svg_size_in(path)
    if crop:
        cx, cy, cw, ch = crop
        sc = (w_in / cw) if w_in else 1.0
        clip = (f'<clipPath id="{pre}crop"><rect x="{cx * 72:.2f}" y="{cy * 72:.2f}" width="{cw * 72:.2f}" '
                f'height="{ch * 72:.2f}"/></clipPath>')
        return (f'<g id="{pre[:-1]}" transform="translate({x_in * 72:.2f} {y_in * 72:.2f}) scale({sc:.4f}) '
                f'translate({-cx * 72:.2f} {-cy * 72:.2f})">{clip}<g clip-path="url(#{pre}crop)">{body}</g></g>')
    scale = f" scale({w_in / w0:.4f})" if w_in and abs(w_in - w0) > 1e-3 else ""
    return f'<g id="{pre[:-1]}" transform="translate({x_in * 72:.2f} {y_in * 72:.2f}){scale}">{body}</g>'


def _png_group(path, name, x_in, y_in, w_in=None):
    from PIL import Image
    pw, ph = Image.open(path).size
    w = w_in or pw / 300.0
    h = w * ph / pw
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    return (f'<g id="{re.sub(r"[^A-Za-z0-9]", "_", name)}"><image x="{x_in * 72:.2f}" y="{y_in * 72:.2f}" '
            f'width="{w * 72:.2f}" height="{h * 72:.2f}" xlink:href="data:image/png;base64,{b64}"/></g>')


def _label(text, x_in, y_in, size_pt, ident):
    # x_in, y_in = top-left of the label, as in the HTML layout; baseline about 0.8 em below the top
    return (f'<text id="{ident}" x="{x_in * 72:.2f}" y="{y_in * 72 + 0.8 * size_pt:.2f}" '
            f'style="font-family:Arial;font-weight:bold;font-size:{size_pt}px">{_html.escape(text)}</text>')


def page_svg(title, page):
    """Absolute-placement pages only (the submitted-page reproductions)."""
    parts = []
    tx, ty = page.get("title_xy", [0.18, 0.2])
    parts.append(_label(title, tx, ty, 13, "figure_title"))
    last, n_same = "x", 1
    for item in page["absolute"]:
        letter, rel, x, y = item[0], item[1], item[2], item[3]
        if letter:
            last, n_same, tag = letter, 1, letter
        else:   # an unlettered part of the previous panel: c, c2, c3 ...
            n_same += 1; tag = f"{last}{n_same}"
        base = "placeholder" if rel.startswith("placeholder:") else os.path.splitext(os.path.basename(rel))[0]
        name = "panel_" + tag + "_" + base
        path = os.path.join(FIG_ROOT, rel)
        w_in = item[4] if len(item) > 4 else None
        if rel.startswith("placeholder:"):
            parts.append(_placeholder_group(rel, name, x, y))
        elif rel.endswith(".png"):
            parts.append(_png_group(path, name, x, y, w_in))
        else:
            crop = item[5] if len(item) > 5 and isinstance(item[5], list) else None
            parts.append(_panel_group(path, name, x, y, w_in, crop))
    for l, x, y in page.get("letters", []):
        parts.append(_label(l, x, y, page.get("letter_pt", 17), f"letter_{l}"))
    return ('<?xml version="1.0" encoding="utf-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" '
            'xmlns:xlink="http://www.w3.org/1999/xlink" width="612pt" height="792pt" viewBox="0 0 612 792" version="1.1">'
            '<rect width="612" height="792" fill="white"/>' + "".join(parts) + "</svg>")


if __name__ == "__main__":
    args = sys.argv[1:]
    png_dir = None
    if "--png" in args:
        i = args.index("--png"); png_dir = args[i + 1]; del args[i:i + 2]
    names = args or sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(LAYOUT_DIR, "*.json")))
    for n in names:
        build(os.path.join(LAYOUT_DIR, n + ".json"), png_dir)
