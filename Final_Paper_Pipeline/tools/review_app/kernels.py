"""One live Jupyter kernel per figure notebook, so a panel can be re-drawn in seconds
after an edit (reload the plotting modules, re-run only that cell), plus the full
nbconvert run that regenerates the saved notebook, values file and Source Data."""
import json, subprocess, sys, threading, time
from jupyter_client import KernelManager
import core

RELOAD = """
import importlib as _il, sys as _sys
for _m in sorted([m for m in list(_sys.modules) if m.startswith('src.plotting')], key=lambda m: m != 'src.plotting.style'):
    _il.reload(_sys.modules[_m])
try:
    config = load_config(); apply_style(config)
except NameError:
    pass
"""


class NotebookKernel:
    def __init__(self, fig):
        self.fig = fig
        self.km = self.kc = None
        self.state, self.progress, self.log, self.lock = "not loaded", "", [], threading.Lock()

    # -- low level
    def _start(self):
        self.km = KernelManager(kernel_name=core.SETTINGS.get("kernel_name", "final_paper_pipeline"))
        self.km.start_kernel(cwd=str(core.NB_DIR))
        self.kc = self.km.client(); self.kc.start_channels(); self.kc.wait_for_ready(timeout=120)

    def _exec(self, code, timeout=3600):
        msg_id = self.kc.execute(code, store_history=False)
        out, err = [], None
        t0 = time.time()
        while True:
            msg = self.kc.get_iopub_msg(timeout=timeout)
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            mt, c = msg["msg_type"], msg["content"]
            if mt == "stream":
                out.append(c["text"])
            elif mt == "error":
                err = "\n".join(c.get("traceback", [])) or f"{c.get('ename')}: {c.get('evalue')}"
            elif mt == "status" and c["execution_state"] == "idle":
                break
            if time.time() - t0 > timeout:
                err = "timed out"; break
        return "".join(out)[-6000:], err

    def _note(self, s):
        self.log.append(f"[{time.strftime('%H:%M:%S')}] {s}"); self.log = self.log[-200:]

    # -- actions (run in background threads)
    def load(self):
        def run():
            with self.lock:
                try:
                    self.state = "starting kernel"; self._note("starting kernel")
                    if self.kc is None:
                        self._start()
                    cells = core.code_cells(self.fig)
                    for n, (_, src) in enumerate(cells, 1):
                        self.state, self.progress = "loading", f"cell {n}/{len(cells)}"
                        out, err = self._exec(src)
                        if err:
                            self.state = "error"; self._note(f"cell {n} failed:\n{_strip(err)}"); return
                    self.state, self.progress = "ready", ""; self._note("notebook loaded; panels can be re-drawn")
                except Exception as e:
                    self.state = "error"; self._note(repr(e))
        threading.Thread(target=run, daemon=True).start()

    def rerender(self, cell_index, with_setup=False):
        """Synchronous: reload plotting code (and optionally re-run the first code cell), then re-run the panel cell."""
        with self.lock:
            if self.state != "ready":
                return {"ok": False, "error": f"kernel is '{self.state}'; load the figure first"}
            cells = core.code_cells(self.fig)
            t0 = time.time()
            if with_setup:
                out, err = self._exec(cells[0][1])
                if err:
                    return {"ok": False, "error": _strip(err)}
            out0, err = self._exec(RELOAD)
            if err:
                return {"ok": False, "error": _strip(err)}
            out, err = self._exec(cells[cell_index][1])
            self._note(f"re-drew cell {cell_index + 1} in {time.time() - t0:.1f} s" + (" (error)" if err else ""))
            return {"ok": err is None, "error": _strip(err) if err else None, "output": out[-3000:],
                    "seconds": round(time.time() - t0, 1)}

    def full_run(self):
        def run():
            with self.lock:
                before = core.manifest(self.fig)
                self.state, self.progress = "full run", "nbconvert"; self._note("full notebook run started")
                jup = str(core.Path(sys.executable).parent / "jupyter")
                p = subprocess.run([jup, "nbconvert", "--to", "notebook", "--execute", "--inplace",
                                    f"--ExecutePreprocessor.kernel_name={core.SETTINGS.get('kernel_name', 'final_paper_pipeline')}",
                                    "--ExecutePreprocessor.timeout=5400", f"{self.fig}.ipynb"],
                                   cwd=str(core.NB_DIR), capture_output=True, text=True)
                if p.returncode != 0:
                    self.state = "error"; self._note("full run failed:\n" + _strip(p.stderr[-4000:])); return
                diff = core.numeric_diff(before, core.manifest(self.fig))
                self.last_diff = diff
                self.state = "ready" if self.kc is not None else "not loaded"; self.progress = ""
                self._note(f"full run done; {len(diff)} value(s) changed in {self.fig}.json")
        self.last_diff = None
        threading.Thread(target=run, daemon=True).start()

    def status(self):
        return {"fig": self.fig, "state": self.state, "progress": self.progress, "log": self.log[-30:],
                "last_diff": getattr(self, "last_diff", None)}

    def shutdown(self):
        try:
            if self.kc: self.kc.stop_channels()
            if self.km: self.km.shutdown_kernel(now=True)
        except Exception:
            pass


def _strip(s):
    import re
    return re.sub(r"\x1b\[[0-9;]*m", "", s or "")


KERNELS = {}


def get(fig):
    if fig not in KERNELS:
        KERNELS[fig] = NotebookKernel(fig)
    return KERNELS[fig]
