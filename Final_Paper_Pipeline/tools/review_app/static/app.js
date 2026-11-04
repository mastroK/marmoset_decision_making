// Figure-review app front end. Talks only to the local server (127.0.0.1).
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const api = async (path, body) => {
  const r = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
};
const S = {figs: [], legends: {}, comments: [], loc: {}, ms: [], cur: null, detail: null, editors: [], poll: null, linkFor: null};

// ---------------------------------------------------------------- shared text
async function loadText() {
  S.legends = await api("/api/legends");
  const c = await api("/api/comments"); S.comments = c.comments; S.loc = c.locations;
  S.ms = await api("/api/manuscript");
}

function mdInline(s) {
  return esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>");
}
function renderLegend(md, letter) {
  if (!md) return '<span class="muted">No draft legend found for this figure.</span>';
  const blocks = []; let cur = null;
  for (const line of md.split("\n")) {
    const m = line.match(/^\*\*([a-h])(?:[-–][a-h])?,\*\*/);
    const isHead = /^###\s/.test(line);
    if (m || isHead || !cur) { cur = {letter: m ? m[1] : null, head: isHead, lines: []}; blocks.push(cur); }
    cur.lines.push(line);
  }
  return blocks.map(b => {
    let html = "", inList = 0;
    for (const raw of b.lines) {
      const ind = raw.match(/^(\s*)- /);
      if (ind) {
        const lvl = ind[1].length >= 2 ? 2 : 1;
        while (inList < lvl) { html += "<ul>"; inList++; }
        while (inList > lvl) { html += "</ul>"; inList--; }
        html += `<li>${mdInline(raw.replace(/^\s*- /, ""))}</li>`;
      } else {
        while (inList) { html += "</ul>"; inList--; }
        if (/^###\s/.test(raw)) html += `<h4>${esc(raw.replace(/^###\s/, ""))}</h4>`;
        else if (raw.trim()) html += `<div>${mdInline(raw)}</div>`;
      }
    }
    while (inList) { html += "</ul>"; inList--; }
    const cls = b.head ? "blk note" : (b.letter && b.letter === letter ? "blk hl" : "blk");
    return `<div class="${cls}" ${b.letter === letter ? 'id="legend-hl"' : ""}>${html}</div>`;
  }).join("");
}

function commentsFor(figName, letter) {
  const out = [];
  for (const c of S.comments) {
    const e = S.loc[c.id]; if (!e) continue;
    const hits = (e.locations || []).filter(l => l.figure === figName && (!letter || !l.panel || l.panel === letter));
    if (hits.length) out.push({c, hits});
  }
  return out;
}
function commentCard(c, hits) {
  const where = hits ? hits.map(h => `<span class="chip ${h.status}">${esc(h.label)}${h.status === "proposed" ? " ?" : ""}</span>`).join("") : "";
  return `<div class="cmt"><span class="id">${esc(c.id)}</span> <span class="muted">${esc(c.numbering || "")}</span>
    <div>${esc(c.gist || "")}</div>${where}
    ${c.response ? `<details><summary class="muted">Reply</summary>${esc(c.response)}</details>` : ""}</div>`;
}

// ---------------------------------------------------------------- figures view
async function buildFigList() {
  S.figs = await api("/api/figures");
  $("#fig-list").innerHTML = S.figs.map(f => `<details ${f.fig === S.cur?.fig ? "open" : ""}><summary>${esc(f.legend_figure)} <span class="muted">${esc(f.fig)}</span></summary>
    ${f.panels.map(p => `<a href="#" data-fig="${esc(f.fig)}" data-svg="${esc(p.svg)}" title="${esc(p.svg)}">${p.letter ? `<b>${p.letter}</b> · ` : ""}${esc(p.stem)}</a>`).join("")}</details>`).join("");
  document.querySelectorAll("#fig-list a").forEach(a => a.onclick = e => { e.preventDefault(); openPanel(a.dataset.fig, a.dataset.svg); });
}

async function openPanel(fig, svg) {
  S.cur = {fig, svg};
  document.querySelectorAll("#fig-list a").forEach(a => a.classList.toggle("on", a.dataset.fig === fig && a.dataset.svg === svg));
  $("#empty").hidden = true; $("#panel").hidden = false;
  const d = S.detail = await api(`/api/panel?fig=${encodeURIComponent(fig)}&svg=${encodeURIComponent(svg)}`);
  $("#panel-title").textContent = `${d.legend_figure}${d.letter ? " " + d.letter : ""} — ${d.stem}`;
  refreshSvg();
  $("#legend-src").textContent = "(draft)";
  $("#legend").innerHTML = renderLegend(S.legends[d.legend_figure], d.letter);
  const hl = $("#legend-hl"); if (hl) hl.scrollIntoView({block: "nearest"});
  const cs = commentsFor(d.legend_figure, d.letter);
  const replaced = ["Figure 7", "Figure 8"].includes(d.legend_figure) || d.fig === "Fig9" || d.fig === "SuppFig5";
  $("#fig-comments").innerHTML = (replaced ? '<div class="muted" style="margin-bottom:6px">Reviewers cite submitted figure numbers; this figure was rebuilt, so links to its legend refer to the submitted version.</div>' : "") +
    (cs.length ? cs.map(x => commentCard(x.c, x.hits)).join("") : '<span class="muted">No comment is linked to this figure yet (link them in Manuscript &amp; comments).</span>');
  buildTabs(); pollKernel();
}
function refreshSvg() { $("#svg").src = `/svg/${encodeURIComponent(S.cur.fig)}/${encodeURIComponent(S.cur.svg)}?t=${Date.now()}`; }
$("#svg").onclick = () => $("#svg").classList.toggle("full");

function editor(el, text, mode, firstLine) {
  const cm = CodeMirror(el, {value: text, mode, lineNumbers: true, indentUnit: 4, viewportMargin: 30, firstLineNumber: firstLine || 1,
    extraKeys: {"Cmd-S": () => el.dispatchEvent(new Event("save")), "Ctrl-S": () => el.dispatchEvent(new Event("save"))}});
  S.editors.push(cm); return cm;
}

async function buildTabs() {
  S.editors = [];
  const d = S.detail;
  // cell
  const tc = $("#t-cell"); tc.innerHTML = "";
  if (d.cell_source == null) tc.innerHTML = '<span class="muted">No cell found for this panel.</span>';
  else {
    tc.insertAdjacentHTML("beforeend", `<div class="edhead">Notebook <code>notebooks/${esc(d.fig)}.ipynb</code>, code cell ${d.cell + 1}
      <span class="spacer"></span><button class="save">Save cell</button><button class="saveredraw">Save &amp; re-draw</button></div><div class="ed"></div>`);
    const cm = editor(tc.querySelector(".ed"), d.cell_source, "python");
    const save = async redraw => { await api("/api/cell", {fig: d.fig, cell: d.cell, source: cm.getValue()}); flash(tc, "Saved to notebook."); if (redraw) redraw_(); };
    tc.querySelector(".save").onclick = () => save(false); tc.querySelector(".saveredraw").onclick = () => save(true);
    tc.querySelector(".ed").addEventListener("save", () => save(false));
  }
  // functions (one editor per module, scrolled to the function)
  const tf = $("#t-funcs"); tf.innerHTML = d.functions.length ? "" : '<span class="muted">This cell calls no plotting-module function.</span>';
  const byMod = {};
  d.functions.forEach(f => (byMod[f.path] = byMod[f.path] || []).push(f));
  for (const [path, fs] of Object.entries(byMod)) {
    const file = await api(`/api/file?path=${encodeURIComponent(path)}`);
    const box = document.createElement("div"); tf.appendChild(box);
    box.innerHTML = `<div class="edhead"><code>${esc(path)}</code> ${fs.map(f => `<button class="jump" data-l="${f.start}">${esc(f.func)} (line ${f.start})</button>`).join("")}
      <span class="spacer"></span><button class="save">Save file</button><button class="saveredraw">Save &amp; re-draw</button></div><div class="ed"></div>`;
    const cm = editor(box.querySelector(".ed"), file.text, "python");
    fs.forEach(f => { for (let l = f.start - 1; l < f.end; l++) cm.addLineClass(l, "background", "cm-hl"); });
    setTimeout(() => { cm.refresh(); cm.scrollIntoView({line: fs[0].start - 1, ch: 0}, 120); }, 50);
    box.querySelectorAll(".jump").forEach(b => b.onclick = () => cm.scrollIntoView({line: +b.dataset.l - 1, ch: 0}, 120));
    const save = async redraw => { await api("/api/file", {path, text: cm.getValue()}); flash(box, "Saved."); if (redraw) redraw_(); };
    box.querySelector(".save").onclick = () => save(false); box.querySelector(".saveredraw").onclick = () => save(true);
    box.querySelector(".ed").addEventListener("save", () => save(false));
  }
  // style & config
  const ts = $("#t-style"); ts.innerHTML = "";
  for (const [path, mode, redrawSetup] of [["src/plotting/style.py", "python", false], ["config.yaml", "yaml", true]]) {
    const file = await api(`/api/file?path=${encodeURIComponent(path)}`);
    const box = document.createElement("div"); ts.appendChild(box);
    box.innerHTML = `<div class="edhead"><code>${esc(path)}</code> <span class="muted">${redrawSetup ? "changes need “Re-run setup + panel”" : "shared by every figure"}</span>
      <span class="spacer"></span><button class="save">Save file</button><button class="saveredraw">Save &amp; ${redrawSetup ? "re-run setup + panel" : "re-draw"}</button></div><div class="ed"></div>`;
    const cm = editor(box.querySelector(".ed"), file.text, mode);
    const save = async redraw => { await api("/api/file", {path, text: cm.getValue()}); flash(box, "Saved."); if (redraw) redraw_(redrawSetup); };
    box.querySelector(".save").onclick = () => save(false); box.querySelector(".saveredraw").onclick = () => save(true);
    box.querySelector(".ed").addEventListener("save", () => save(false));
  }
  renderValues(); renderChanges();
}

function jsonTree(v, key, open) {
  if (v && typeof v === "object") {
    const ents = Array.isArray(v) ? v.map((x, i) => [i, x]) : Object.entries(v);
    const kids = ents.map(([k, x]) => jsonTree(x, k, false)).join("");
    return `<details ${open ? "open" : ""}><summary><span class="k">${esc(key)}</span> <span class="muted">${Array.isArray(v) ? `[${v.length}]` : `{${ents.length}}`}</span></summary>${kids}</details>`;
  }
  const cls = typeof v === "number" ? "n" : "s";
  const val = typeof v === "number" ? (Number.isInteger(v) ? v : +v.toPrecision(6)) : JSON.stringify(v);
  return `<div class="leaf"><span class="k">${esc(key)}</span>: <span class="${cls}">${esc(val)}</span></div>`;
}
async function renderValues() {
  const d = S.detail, tv = $("#t-values");
  const keys = Object.keys(d.values || {});
  tv.innerHTML = `<div class="edhead">Keys this cell writes to <code>outputs/values_manifests/${esc(d.fig)}.json</code> (as last saved by a full run)
    <span class="spacer"></span><button id="allvals">Show whole values file</button></div>
    <div class="json">${keys.length ? keys.map(k => jsonTree(d.values[k], k, true)).join("") : '<span class="muted">This cell writes no top-level values key.</span>'}</div>`;
  $("#allvals").onclick = async () => { const m = await api(`/api/manifest?fig=${encodeURIComponent(d.fig)}`); tv.querySelector(".json").innerHTML = jsonTree(m, d.fig + ".json", true); };
}
async function renderChanges() {
  const ch = await api("/api/changes");
  $("#t-changes").innerHTML = ch.length ? ch.map(c => `<div class="edhead"><code>${esc(c.path)}</code> <span class="muted">vs. backup taken before your first save this session</span></div>
    <pre class="diff">${c.diff.split("\n").map(l => `<span class="${l.startsWith("+") && !l.startsWith("+++") ? "a" : l.startsWith("-") && !l.startsWith("---") ? "d" : ""}">${esc(l)}</span>`).join("\n")}</pre>`).join("")
    : '<span class="muted">No files changed in this session.</span>';
}
function flash(el, msg) { const s = document.createElement("span"); s.className = "muted"; s.textContent = " " + msg; el.querySelector(".edhead").appendChild(s); setTimeout(() => s.remove(), 2500); }

async function redraw_(withSetup) {
  const d = S.detail; if (d.cell == null) return;
  $("#redraw-msg").textContent = "Re-drawing…";
  try {
    const r = await api("/api/kernel/rerender", {fig: d.fig, cell: d.cell, with_setup: !!withSetup});
    if (r.ok) { refreshSvg(); $("#redraw-msg").textContent = `Re-drawn in ${r.seconds} s. Values file not updated until a full run.`; }
    else { $("#redraw-msg").textContent = "Re-draw failed (see Log)."; logBox(r.error || ""); showTab("log"); }
  } catch (e) { $("#redraw-msg").textContent = e.message; }
  renderChanges();
}
function logBox(extra) {
  const k = S.kstatus || {log: []};
  let html = `<pre class="diff">${esc((k.log || []).join("\n"))}${extra ? "\n\n" + esc(extra) : ""}</pre>`;
  if (k.last_diff) html += k.last_diff.length
    ? `<h4>Values that changed in the last full run (${k.last_diff.length})</h4><table class="diff">${k.last_diff.slice(0, 300).map(x => `<tr><td>${esc(x.path)}</td><td>${esc(x.before)}</td><td>→ ${esc(x.after)}</td></tr>`).join("")}</table>`
    : '<p style="color:var(--ok)">Last full run: no value in the values file changed.</p>';
  $("#t-log").innerHTML = html;
}
async function pollKernel() {
  clearTimeout(S.poll);
  if (!S.cur) return;
  const k = S.kstatus = await api(`/api/kernel?fig=${encodeURIComponent(S.cur.fig)}`);
  const pill = $("#kstate");
  pill.textContent = k.state + (k.progress ? ` (${k.progress})` : "");
  pill.className = "pill " + (k.state === "ready" ? "ready" : k.state === "error" ? "error" : ["not loaded"].includes(k.state) ? "" : "busy");
  const busy = !["ready", "not loaded", "error"].includes(k.state);
  $("#b-load").disabled = busy || k.state === "ready"; $("#b-redraw").disabled = $("#b-setup").disabled = k.state !== "ready";
  $("#b-full").disabled = busy;
  if (!$("#t-log").hidden) logBox();
  if (busy) S.poll = setTimeout(pollKernel, 1500);
  else if (k.state === "ready" && S.wasFull) { S.wasFull = false; refreshSvg(); const d = await api(`/api/panel?fig=${encodeURIComponent(S.cur.fig)}&svg=${encodeURIComponent(S.cur.svg)}`); S.detail.values = d.values; renderValues(); logBox(); showTab("log"); }
}
$("#b-load").onclick = async () => { await api("/api/kernel/load", {fig: S.cur.fig}); pollKernel(); };
$("#b-redraw").onclick = () => redraw_(false);
$("#b-setup").onclick = () => redraw_(true);
$("#b-full").onclick = async () => {
  if (!confirm("Re-run the whole notebook with nbconvert? This rewrites the saved notebook, values file, figures and Source Data, and can take several minutes.")) return;
  S.wasFull = true; await api("/api/kernel/fullrun", {fig: S.cur.fig}); pollKernel();
};
function showTab(t) {
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("on", b.dataset.t === t));
  document.querySelectorAll(".tabbody").forEach(x => x.hidden = x.id !== "t-" + t);
  if (t === "log") logBox(); if (t === "changes") renderChanges();
  setTimeout(() => S.editors.forEach(e => e.refresh()), 30);
}
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => showTab(b.dataset.t));

// ---------------------------------------------------------------- manuscript & comments view
function locChips(idx) {
  const out = [];
  for (const c of S.comments) for (const l of (S.loc[c.id]?.locations || [])) if (l.idx === idx) out.push({c, l});
  return out;
}
function renderMs() {
  const paras = S.ms; let html = "", outline = "";
  for (const p of paras) {
    if (p.kind === "heading") {
      const anchor = "h" + p.idx;
      html += `<h3 class="ms-h" id="${anchor}">${esc(p.label)}</h3>`;
      const n = paras.filter(q => q.kind === "para" && (q.section === p.section) && (p.figure ? q.figure === p.figure : true)).reduce((a, q) => a + locChips(q.idx).length, 0);
      outline += `<a href="#${anchor}" style="padding-left:${p.label.includes("›") || p.figure ? 14 : 4}px">${esc(p.label)} ${p.figure || p.label.includes("›") ? "" : `<span class="n">${n}</span>`}</a>`;
    } else {
      const chips = locChips(p.idx).map(({c, l}) => `<span class="chip ${l.status}" data-id="${esc(c.id)}">${esc(c.id)}${l.status === "proposed" ? " ?" : ""}</span>`).join("");
      html += `<div class="para" data-idx="${p.idx}"><div class="lab">${esc(p.label)}</div>${esc(p.text)}<div>${chips}</div></div>`;
    }
  }
  $("#ms-text").innerHTML = html; $("#ms-outline").innerHTML = outline;
  document.querySelectorAll("#ms-text .chip").forEach(ch => ch.onclick = () => showComment(ch.dataset.id));
  document.querySelectorAll("#ms-text .para").forEach(el => el.onclick = e => {
    if (!S.linkFor || e.target.classList.contains("chip")) return;
    addLink(S.linkFor, +el.dataset.idx);
  });
  renderCommentList();
}
function renderCommentList() {
  const f = $("#c-filter").value;
  const rows = S.comments.filter(c => {
    const e = S.loc[c.id] || {locations: []}, L = e.locations || [];
    if (f === "general") return e.general;
    if (f === "unlinked") return !e.general && !L.some(l => l.status !== "proposed");
    if (f === "proposed") return L.some(l => l.status === "proposed");
    return true;
  });
  $("#c-list").innerHTML = rows.map(c => {
    const L = S.loc[c.id]?.locations || [];
    const conf = L.filter(l => l.status !== "proposed").length, prop = L.length - conf;
    return `<div class="row ${S.selC === c.id ? "sel" : ""}" data-id="${esc(c.id)}"><b>${esc(c.id)}</b> <span class="muted">${conf} confirmed · ${prop} proposed</span><br>${esc((c.gist || "").slice(0, 110))}</div>`;
  }).join("");
  document.querySelectorAll("#c-list .row").forEach(r => r.onclick = () => showComment(r.dataset.id));
}
$("#c-filter").onchange = renderCommentList;

function showComment(id) {
  S.selC = id; S.linkFor = null; document.querySelectorAll(".para").forEach(p => p.classList.remove("target"));
  const c = S.comments.find(x => x.id === id), e = S.loc[id] || {locations: []};
  const locs = (e.locations || []).map((l, i) => `<div class="loc"><span class="chip ${l.status}">${l.status}</span>
      <a href="#" data-idx="${l.idx}">${esc(l.label)}</a> <span class="muted">${esc(l.source)}${l.score != null ? " · " + l.score : ""}</span>
      <span class="spacer"></span>${l.status === "proposed" ? `<button data-a="ok" data-i="${i}">Confirm</button>` : ""}<button data-a="rm" data-i="${i}">Remove</button></div>`).join("");
  $("#c-detail").className = "";
  $("#c-detail").innerHTML = `<b>${esc(c.id)}</b> <span class="muted">${esc(c.numbering || "")} · ${esc(c.category || "")} · ${esc(c.progress || "")}</span>
    <div class="q">${esc(c.verbatim || c.gist || "")}</div>
    ${c.response ? `<details><summary>Reply (from the tracker)</summary>${esc(c.response)}</details>` : '<div class="muted">No reply written yet.</div>'}
    ${(c.changes || []).map(ch => `<details><summary>Planned change: ${esc(ch.where)}</summary>${esc(ch.text)}</details>`).join("")}
    <h4>Where in the manuscript</h4>${e.general ? '<div class="muted">General (editorial checklist): no specific passage.</div>' : ""}${locs || '<div class="muted">No locations yet.</div>'}
    <div style="margin-top:6px"><button id="addlink">Link to a paragraph…</button> <button id="confirmall">Confirm all proposed</button></div>
    <div style="margin-top:6px"><textarea id="cnote" rows="2" placeholder="Note to self">${esc(e.note || "")}</textarea><button id="savenote">Save note</button></div>`;
  $("#c-detail").querySelectorAll("a[data-idx]").forEach(a => a.onclick = ev => { ev.preventDefault(); const el = document.querySelector(`.para[data-idx="${a.dataset.idx}"]`); if (el) { el.scrollIntoView({block: "center"}); el.style.outline = "2px solid #D55E00"; setTimeout(() => el.style.outline = "", 1500); } });
  $("#c-detail").querySelectorAll("button[data-a]").forEach(b => b.onclick = () => {
    const L = e.locations; const i = +b.dataset.i;
    if (b.dataset.a === "ok") L[i].status = "confirmed"; else L.splice(i, 1);
    saveLoc(id, e);
  });
  $("#addlink").onclick = () => { S.linkFor = id; document.querySelectorAll(".para").forEach(p => p.classList.add("target")); $("#addlink").textContent = "Now click a paragraph in the text…"; };
  $("#confirmall").onclick = () => { (e.locations || []).forEach(l => { if (l.status === "proposed") l.status = "confirmed"; }); saveLoc(id, e); };
  $("#savenote").onclick = () => { e.note = $("#cnote").value; saveLoc(id, e); };
  renderCommentList();
}
function addLink(id, idx) {
  const p = S.ms.find(x => x.idx === idx); const e = S.loc[id] || {general: false, locations: []};
  if (!e.locations.some(l => l.idx === idx)) e.locations.push({idx, label: p.label, figure: p.figure || null, panel: p.panel || null, source: "added by hand", score: null, status: "added"});
  S.linkFor = null; document.querySelectorAll(".para").forEach(q => q.classList.remove("target"));
  saveLoc(id, e);
}
async function saveLoc(id, entry) {
  await api("/api/locations", {id, entry}); S.loc[id] = entry;
  const y = $("#ms-text").scrollTop; renderMs(); $("#ms-text").scrollTop = y; showComment(id);
}

// ---------------------------------------------------------------- modes
function mode(m) {
  $("#view-fig").hidden = m !== "fig"; $("#view-ms").hidden = m !== "ms";
  $("#mode-fig").classList.toggle("on", m === "fig"); $("#mode-ms").classList.toggle("on", m === "ms");
  if (m === "ms") renderMs();
}
$("#mode-fig").onclick = () => mode("fig");
$("#mode-ms").onclick = () => mode("ms");
$("#reload-text").onclick = async () => { await loadText(); if (S.cur) openPanel(S.cur.fig, S.cur.svg); if (!$("#view-ms").hidden) renderMs(); };

(async () => { await loadText(); await buildFigList(); })();
