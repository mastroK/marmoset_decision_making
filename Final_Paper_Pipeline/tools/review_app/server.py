"""Figure-review app for the marmoset paper. Local only (127.0.0.1).

    python tools/review_app/server.py          # from Final_Paper_Pipeline/, with the pipeline's Python
    then open http://127.0.0.1:8790

Paths to the draft legends, the tracker data and the working manuscript are read from
tools/review_app/local_settings.json (not committed)."""
import json, mimetypes, sys, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core, kernels

STATIC = core.APP / "static"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send((STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/static/"):
                p = (STATIC / unquote(u.path[8:])).resolve()
                if STATIC not in p.parents:
                    return self._send({"error": "no"}, code=403)
                return self._send(p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            if u.path.startswith("/svg/"):
                fig, name = unquote(u.path[5:]).split("/", 1)
                p = (core.FIG_DIR / fig / name).resolve()
                if core.FIG_DIR not in p.parents or p.suffix != ".svg":
                    return self._send({"error": "no"}, code=403)
                return self._send(p.read_bytes(), "image/svg+xml")
            if u.path == "/api/figures":
                return self._send([{"fig": f, "legend_figure": core.legend_name(f), "panels": core.panels(f)}
                                   for f in core.FIGURES if (core.NB_DIR / f"{f}.ipynb").exists()])
            if u.path == "/api/panel":
                return self._send(core.panel_detail(q["fig"], q["svg"]))
            if u.path == "/api/legends":
                return self._send(core.legends())
            if u.path == "/api/file":
                p = (core.PIPE / q["path"]).resolve()
                if core.PIPE not in p.parents:
                    return self._send({"error": "no"}, code=403)
                return self._send({"path": q["path"], "text": p.read_text()})
            if u.path == "/api/manifest":
                return self._send(core.manifest(q["fig"]))
            if u.path == "/api/manuscript":
                return self._send(core.manuscript())
            if u.path == "/api/comments":
                return self._send({"comments": core.comments(), "locations": core.load_locations()})
            if u.path == "/api/kernel":
                return self._send(kernels.get(q["fig"]).status())
            if u.path == "/api/changes":
                return self._send(core.changes())
            return self._send({"error": "not found"}, code=404)
        except Exception as e:
            return self._send({"error": repr(e), "trace": traceback.format_exc()}, code=500)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            b = self._body()
            if u.path == "/api/file":
                core.write_file(b["path"], b["text"]); return self._send({"ok": True})
            if u.path == "/api/cell":
                core.write_cell(b["fig"], int(b["cell"]), b["source"]); return self._send({"ok": True})
            if u.path == "/api/kernel/load":
                kernels.get(b["fig"]).load(); return self._send({"ok": True})
            if u.path == "/api/kernel/rerender":
                return self._send(kernels.get(b["fig"]).rerender(int(b["cell"]), bool(b.get("with_setup"))))
            if u.path == "/api/kernel/fullrun":
                kernels.get(b["fig"]).full_run(); return self._send({"ok": True})
            if u.path == "/api/locations":
                loc = core.load_locations(); loc[b["id"]] = b["entry"]; core.reanchor({b["id"]: loc[b["id"]]})
                core.save_locations(loc)
                return self._send({"ok": True})
            if u.path == "/api/locations/repropose":
                old = core.load_locations(); new = core.propose_locations()
                for cid, e in new.items():   # keep anything the author confirmed or added
                    kept = [l for l in old.get(cid, {}).get("locations", []) if l.get("status") in ("confirmed", "added")]
                    ids = {l["idx"] for l in kept}
                    e["locations"] = kept + [l for l in e["locations"] if l["idx"] not in ids]
                    if old.get(cid, {}).get("note"):
                        e["note"] = old[cid]["note"]
                core.save_locations(new); return self._send({"ok": True})
            return self._send({"error": "not found"}, code=404)
        except PermissionError as e:
            return self._send({"error": str(e)}, code=403)
        except Exception as e:
            return self._send({"error": repr(e), "trace": traceback.format_exc()}, code=500)


def main():
    port = int(core.SETTINGS.get("port", 8790))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Figure review app: http://127.0.0.1:{port}   (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for k in kernels.KERNELS.values():
            k.shutdown()


if __name__ == "__main__":
    main()
