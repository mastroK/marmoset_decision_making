# Figure review app

A local page for revising figures: pick a panel and see, side by side, its figure, the notebook cell and plotting function that draw it, the values it writes, its draft legend, and the reviewer comments linked to it. You can edit code and re-draw the panel in seconds.

It runs on your machine only (127.0.0.1) and needs nothing beyond the pipeline's Python environment.

## Start

From `Final_Paper_Pipeline/`:

    python tools/review_app/server.py      # with the pipeline's Python environment (bandit_env)

Then open http://127.0.0.1:8790. Stop it with Ctrl-C.

Paths to the draft legends, the revision tracker and the working manuscript are set in `local_settings.json`. That file is not committed.

## Figures view

1. **Load figure.** Runs the figure's notebook once in a live kernel. This takes the notebook's normal run time.
2. **Edit.** Change the panel's cell, its plotting function (the function is highlighted in its module), `style.py` or `config.yaml`. Save with Cmd-S or the Save buttons. Every file is backed up before its first save in a session; the backups go to `.backups/`, which is not committed.
3. **Re-draw panel.** Reloads the plotting code and re-runs only that cell, usually in a few seconds. Use **Re-run setup + panel** after changing `config.yaml` or anything set in the notebook's first cell.
4. **Full run & check values.** Re-runs the whole notebook as the official outputs (notebook, values file, figures, Source Data). Afterwards, the Log tab lists every number in the values file that changed. A purely visual edit should change none.

The **My changes** tab shows what you edited this session.

## Manuscript & comments view

- **The manuscript.** Shown section by section, as it reads with tracked changes accepted. Save in Word, then press **Reload text**.
- **Comment links.** Each comment is linked to the passages it concerns, from three sources:
  - the tracker's planned-change locations;
  - figure mentions in the comment;
  - text similarity, which gives proposals only (dashed chips with "?").
- **Editing links.** Confirm or remove each proposal, or link a comment to any paragraph by hand.
- **Where links are saved.** In `comment_locations.json`, in the tracker's data folder. The tracker's own files are never written.
- **Links follow their paragraphs when the text is edited.** Each link stores the start of its paragraph. If the paragraph is rewritten beyond recognition, the link is marked "lost" (orange) for you to re-link.
- **Figure numbers.** Reviewers cite the submitted figure numbers. Links to the Figure 7 and 8 legends refer to the submitted versions.
