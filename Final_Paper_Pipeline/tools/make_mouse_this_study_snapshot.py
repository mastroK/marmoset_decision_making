"""Write the frozen data snapshot for the mice tested for this study (internal name PT2026).

The lab's export (PT_cohort_all_probs_df.csv) holds every mouse in the colony and keeps growing; the analysis
uses only wild-type mice before the pre-registered crossover. This script applies exactly the first filter of
`src/behavior_metrics/pt2026_data.load_pt2026_trials` (Genotype == config genotype, Date < crossover_start_date,
read in chunks so later rows are never held in memory) and writes, into
`_source_archive/data_snapshots/mouse_this_study/`:

  mouse_this_study_trials.csv          the kept trial rows, only the columns the loader reads
  mouse_this_study_session_record.csv  the session record for those sessions (no Owner column)
  PROVENANCE.json                      source files, their SHA-256, filters, row counts, date written

The loader's remaining steps (block-range rule, checks, phases) still run on the snapshot, so the trials analysed
are unchanged. Run from Final_Paper_Pipeline/ with the config still pointing at the lab export:
    python tools/make_mouse_this_study_snapshot.py <source_dir>
"""
import datetime, hashlib, json, os, sys

import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from src.io.load_snapshots import load_config
from src.behavior_metrics import pt2026_data as ptd

OUT_DIR = os.path.abspath(os.path.join("..", "_source_archive", "data_snapshots", "mouse_this_study"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(src_dir):
    config = load_config()
    c = dict(config["fig9"]["pt2026"])
    trials_src = os.path.join(src_dir, c["trials_file"])
    rec_src = os.path.join(src_dir, c["session_record_file"])
    cross, geno = str(c["crossover_start_date"]), c["genotype"]
    parts, n_read, n_geno, n_cross = [], 0, 0, 0
    for ch in pd.read_csv(trials_src, usecols=ptd.TRIAL_COLS, chunksize=int(c["read_chunksize"]), low_memory=False):
        n_read += len(ch)
        ch = ch[ch["Genotype"] == geno]
        n_geno += len(ch)
        late = ch["Date"] >= cross
        n_cross += int(late.sum())
        parts.append(ch[~late])
    pt = pd.concat(parts, ignore_index=True)   # source column order, as the loader sees it
    assert (pt["Genotype"] == geno).all() and (pt["Date"] < cross).all()
    rec = pd.read_csv(rec_src)
    rec = rec[rec["Session ID"].isin(set(pt["Session ID"]))].drop(columns=["Owner"], errors="ignore")
    assert set(pt["Session ID"]) <= set(rec["Session ID"])

    os.makedirs(OUT_DIR, exist_ok=True)
    t_out = os.path.join(OUT_DIR, "mouse_this_study_trials.csv")
    r_out = os.path.join(OUT_DIR, "mouse_this_study_session_record.csv")
    pt.to_csv(t_out, index=False)
    rec.to_csv(r_out, index=False)
    prov = {
        "written": datetime.date.today().isoformat(),
        "script": "Final_Paper_Pipeline/tools/make_mouse_this_study_snapshot.py",
        "source_trials_file": os.path.basename(trials_src), "source_trials_sha256": sha256(trials_src),
        "source_trials_modified": datetime.datetime.fromtimestamp(os.path.getmtime(trials_src)).isoformat(timespec="seconds"),
        "source_session_record_file": os.path.basename(rec_src), "source_session_record_sha256": sha256(rec_src),
        "filters": {"genotype": geno, "date_before_crossover_start": cross,
                    "session_record": "rows for the kept sessions only; Owner column removed"},
        "columns": list(pt.columns),
        "n_rows_in_source": n_read, "n_rows_genotype_kept": n_geno, "n_rows_crossover_dropped": n_cross,
        "n_rows_written": int(len(pt)), "n_mice": int(pt["Mouse"].nunique()),
        "n_sessions": int(pt["Session ID"].nunique()), "n_session_record_rows": int(len(rec)),
        "date_range": [str(pt["Date"].min()), str(pt["Date"].max())],
        "trials_sha256": sha256(t_out), "session_record_sha256": sha256(r_out),
        "not_applied_here": "block-range rule, laser/sex checks and phase split: applied by pt2026_data.load_pt2026_trials",
    }
    json.dump(prov, open(os.path.join(OUT_DIR, "PROVENANCE.json"), "w"), indent=2)
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
