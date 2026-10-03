# Poster figure spec — marmoset states → mouse → mouse lifespan (2026)

Deliverable: poster-ready **SVG** figures (text as real text, Arial, poster-native sizes)
that the author places into the poster. No PowerPoint is built here.

Shared style: `poster_style.py` (import, call `apply()`, save with `save()`). Palette =
manuscript canonical state colors; conditions = Fig 8 colors (+ 70-30); species and sex
colors defined there. Target placement: 48 × 36 in poster, figures 7–12 in wide, smallest
text ≈ 18 pt at 100 %.

Output layout
```
section1_marmoset/figures/S1_*.svg (+ .png preview)   build_section1*.py   manifest.json
section2_mouse/figures/S2_*.svg                         build_section2*.py   manifest.json
section3_lifespan/figures/S3_*.svg                      build_section3*.py   manifest.json
FIGURE_INDEX.md  (assembled from the manifests: file → what it shows, data source, key numbers, caveats)
```

Rules for every builder
- Read-only outside this directory: never modify, move or delete files elsewhere in any repo; no git commands that change state; never push (remote is public). Do not try to mount network volumes.
- Do not use `analyses/synthetic_bias_identifiability/` or the RA6 marmoset-aging outputs (`Final_Paper_Pipeline/.../RA6*`): the user has marked both not-for-publication.
- Numbers must come from, or be checked against, the pipeline's own manifests/CSVs. Never tune anything to match a printed value; if a recomputed number differs from a manifest, say so in the manifest `caveats`.
- Each SVG = one concept, no diagnostic suptitles, no panel letters (the author adds them on the poster), short titles, concise legends, `n` stated once per figure.
- After saving: `poster_style.assert_text_is_text(path)`; look at the PNG preview and fix overlaps/clipping before declaring done.

## Section 1 — Marmoset decision-making states (manuscript, 5 animals, 80-20 2-ABT)
Data: `Final_Paper_Pipeline` (snapshots in `_source_archive/data_snapshots/`, code in `src/`, values in `outputs/values_manifests/*.json`, legends in `notebooks/*.ipynb`).

| ID | Figure | Source / approach |
|---|---|---|
| S1_01 | Task progression schematic: VDT (100-0, cued blocks) → VDT with reversals (100-0, uncued) → 2-ABT (80-20, uncued). Timeline of P(reward) for the two options across blocks per stage. | Drawn from the Methods description (manuscript_full.txt in scratchpad; Fig 1–3 legends). |
| S1_02 | Trials per session per animal and total trials per task (VDT / VDT-reversal / 2-ABT). | `analyses/task_overview/{per_animal_trials_by_task,task_totals}.csv` |
| S1_03 | Representative 2-ABT session colored by the 7 states (Fig 7a; Knuckles). Block structure, choices/rewards + rolling accuracy, state strip. | Fig7.ipynb pipeline (`state_features` → `classify_state_v7`), `plotting/fig7.plot_panel_a` logic at poster scale. |
| S1_04 | How states are defined: rolling accuracy × rolling switch rate map with regions (Exploitation / Directed / Random exploration), side panel for Left/Right Bias (P(right) and deviation thresholds), and the 5-trial post-reversal fast/slow Adaptation rule. | `config.yaml` state_taxonomy thresholds; `state_classifier.py` branch order. |
| S1_05 | K-means recovers the states: PC1×PC2 and PC1×PC3 scatter colored by cluster (Fig 6b) with ARI train/test in the title. | `state_clustering.run_kmeans_validation` on the 80-20 snapshot; Fig6.json (ARI 0.848 / 0.851; PC var 37.7/28.3/25.0 %). |
| S1_06 | State occupancy per animal, stacked (Fig 7h). | Fig7.json panel_h_occupancy_pct. |
| S1_07a | Win-stay / lose-switch by state (Fig 7e). | Fig7 pipeline / Fig7.json. |
| S1_07b | Q-value violation rate by state (Fig 7f). | Fig7 pipeline / Fig7.json. |
| S1_07c | State space: lose-switch × Q-alignment per state (Fig 7b). | Fig7.json panel_b. |
| S1_08 | Trial-to-trial transition matrix, 5 non-adapting states (Fig 7d). | Fig7.json panel_d_transition_matrix. |
| S1_09 | Reward predictability reorganizes states: 80-20 vs 100-0 occupancy per state, paired per animal (Fig 8c, non-adapting denominator — state it). | Fig8 pipeline / Fig8.json panel_c. |
| S1_10 | State occupancy across reward probability 100-0 → 90-10 → 80-20 (5-state classifier, uncued sessions, same classifier as Section 2), per animal + mean. | `analyses/RA6_9010_vs_8020/occupancy_marmoset.csv` (5 animals). |
| S1_11 | Error correction sharpens under deterministic reward: P(switch) vs consecutive losses in Exploitation, 80-20 vs 100-0 (Fig 8e). | Fig8 pipeline / Fig8.json panel_e. |

## Section 2 — The same classifier applied to mice (Beron 6 mice; WCL 7 mice)
Data: `cross_species_comparison/` (Beron CSV, `outputs/*_thresholds/`, `mouse_kmeans_pca_validation.py`), `analyses/RA6_9010_vs_8020/*.csv`, `cross_species_comparison/matched_volatility_cohort1/*.csv`.

| ID | Figure | Source |
|---|---|---|
| S2_01 | Mouse vs marmoset task structure: block-length distributions (marmoset median 20, Beron 33, WCL 27) + dataset sizes. | RA6 `block_lengths_*.csv`, WCL `block_lengths_wcl.csv`, session/trial counts. |
| S2_02 | Representative mouse session colored by the 5 states (marmoset thresholds), same layout as S1_03. | `outputs/marmoset_thresholds/df_classified.csv` (Behavioral_State per trial). |
| S2_03 | K-means recovers the same states in mice: PCA scatter (ARI 0.853 / 0.855; PC var 52.5/25.1/20.5 %). | `mouse_kmeans_pca_validation.py` pipeline + its manifest. |
| S2_04 | State occupancy by reward probability, both species, 5 states (marmoset 100-0/90-10/80-20; mouse 90-10/80-20/70-30), per animal + mean. | RA6 `occupancy_marmoset.csv`, `occupancy_mouse.csv`. |
| S2_05 | Exploitation occupancy falls at every uncertainty step in both species: per-animal deltas, 4 arms. | RA6 `paired_*_deltas.csv`. |
| S2_06 | Species divergence axis: ΔBias vs ΔDirected Exploration per animal at 90-10→80-20 (marmoset, Beron, WCL) with unity line. | RA6 `mouse_vs_marmoset_axis_points.csv`. |
| S2_07 | Sticky Q-learning parameters (α, β, κ) by condition, both species. | `outputs/marmoset_thresholds/{marmoset_,}sticky_model_params_by_*.csv`. |
| S2_08 | Performance by condition (accuracy, reward rate), both species. | RA6 `performance_*.csv`, WCL `performance_wcl.csv`. |

## Section 3 — States across the mouse lifespan (identical classifier)
Data (local): `thyroid_aging_behavior/data/interim/bandit_trials_subset.parquet` (37 mice: 19 Aging_Cohort_KM males, 17 Female_aging females, 1 young_cohort; retrain 0–6; 2023-09 → 2026-02; columns Trial, blockTrial, 0_ITI, 0_trialDuration, Decision, Reward, Session ID, Condition, Switch, Target, Block ID, retrain, Cohort_Name, Date, Mouse). Ages: `thyroid_aging_behavior/data/processed/animal_table.csv` (sample_id, animal, sex, dob, cohort; ELISA id "FC10B" = bandit "10B"). Cross-sectional first-exposure measures for 113 mice: `thyroid_aging_behavior/results/05_hochbaum_t3_comparison/per_animal_measures.csv`. Final build (2026-10-02, drive remounted): `build_section3_states.py --data <ALL_merged_df.csv> <PT_cohort_merged_df.csv>` — the full aging export (`3-Nosepoke_Aging/2-Output/Updated_11102025/ALL_merged_df.csv`: 115 WT mice, 77 M / 38 F, cohorts Aging_Cohort_KM, Aging_Cohort_WCL, Female_aging, young_cohort, retrain 0–6) plus the new all-male PT2026 cohort (`3-Nosepoke_KLA/2-Output/PT/PT_cohort_merged_df.csv`: 40 males, first exposure Aug–Sep 2026, DOB in file; genotypes WT / PV-Cre / SST-Cre, no virus). Sex and DOB come from the files' own columns; the 182 laser-stim trials are dropped; only 80-20 sessions are used. The 37-mouse parquet remains the offline fallback (default `--data`).
Classifier: `cross_species_comparison/run_pipeline.py` `add_rolling_features` + `classify_state_updated_noAdapting` with THRESHOLD_SETS["marmoset"] (headline, identical to Section 2) and ["mouse_calibrated"] (sensitivity). 80-20 sessions only; exclude 100-0 shaping; exclude sessions where Target mirrors Decision on every trial.

| ID | Figure | Notes |
|---|---|---|
| S3_01 | Age coverage: each mouse's sessions vs age (weeks), colored by sex; retrain blocks visible; first-exposure ages of the 113-mouse cross-sectional set as a marginal. | |
| S3_02 | Same mouse young vs old: two representative sessions with states (S1_03 layout). | one KM male |
| S3_03 | State occupancy vs age, 5 states: per-mouse longitudinal (per retrain block) + binned mean ± SEM, by sex. Sensitivity version with mouse_calibrated thresholds as S3_03b. | |
| S3_04 | First-exposure (retrain = 0) occupancy by age group, by sex. | if ≥ 3 age groups present |
| S3_05 | Within-state response timing vs age: mean ITI inside Exploitation and inside exploration states per block vs age. | 0_ITI |
| S3_06 | Side bias vs age: Left+Right Bias occupancy and |choice deviation| per block vs age, by sex. | |
| S3_07 | Choice rigidity vs age: win-stay, lose-switch (and sticky-Q κ if fits finish) per block vs age, by sex. | |
| S3_08 | First exposure across the lifespan (113 mice): p(high), P(switch), trial duration, ITI vs age by sex. | per_animal_measures.csv |
