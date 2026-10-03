# Poster figure index

All figures are SVG with text kept as text (Arial). Sizes are poster-native: place at 100 % on a 48 × 36 in poster (smallest text ≈ 18 pt). A `.png` preview sits next to every SVG. Palette and type scale: `poster_style.py`. Spec: `FIGURE_SPEC.md`.

## Section 1 — Marmoset decision-making states

Scripts: `section1_marmoset/build_section1_core.py`, `section1_marmoset/build_section1_predictability.py`, `section1_marmoset/build_section1_task.py`

### S1_01 — Task progression: VDT → VDT with reversals → 2-ABT
`section1_marmoset/figures/S1_01_task_progression.svg`  (12.0 x 6.4)

Schematic of the three touchscreen stages drawn side by side. For each stage a timeline of P(reward) for the two options across 4 blocks of 20 trials: VDT = 1/0 with cued block changes (new stimulus pair in new quadrants, solid vertical line); VDT with reversals = the same two stimuli at fixed positions, 1/0 reversing at uncued points (dashed); 2-ABT = two identical stimuli at fixed positions, 0.8/0.2 reversing at uncued points. Mini screens above each block show the stimuli and their positions. Deterministic stages use COND_COLORS['100-0'], the 2-ABT uses COND_COLORS['80-20'].

Data: `manuscript_full.txt (Methods: Task Design, Task Progression; scratchpad extract)`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/notebooks/Fig1.ipynb (panel a legend)`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/notebooks/Fig2.ipynb (panel a legend)`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/notebooks/Fig3.ipynb (panel a legend)`

Key numbers:
- P(reward) 1 / 0 in VDT and VDT with reversals; 0.8 / 0.2 in the 2-ABT (Methods, Fig 1-3 legends)
- Block length drawn as 20 trials x 4 blocks for illustration only (Methods: blocks are of variable length)

Caveats:
- Schematic, not data: block lengths and the number of blocks are illustrative; real blocks were of variable length.
- The Fig 2 legend notes that in the reversal stage a reversal block was followed by a cued transition to two new stimuli in new locations; the schematic shows only the uncued reversals, as specified.
- Stimulus shapes/positions are placeholders chosen to convey 'new pair, new quadrants' (VDT), 'same pair, fixed positions' (reversals) and 'identical stimuli, fixed positions' (2-ABT); they are not the actual stimuli.

### S1_02 — Trials per session and total trials per task
`section1_marmoset/figures/S1_02_trials_per_task.svg`  (12.0 x 7.2)

Left: trials per session (mean across that animal's sessions), one dot per animal in the marmoset animal colours, with the across-animal mean ± SEM as a bar; animals with < 5 sessions are open circles (same convention as analyses/task_overview). Right: total trials per task with n sessions and n animals annotated. Bars are tinted by reward schedule (deterministic 100-0 vs probabilistic). Task order VDT, VDT with reversals, 2-ABT. Colony-wide (10 animals across tasks), not restricted to the 5-animal 2-ABT cohort.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/task_overview/per_animal_trials_by_task.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/task_overview/task_totals.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/task_overview/build_task_overview.py`

Key numbers:
- VDT: 39,776 trials, 106 sessions, 4 animals; mean trials/session across animals = 285.0 ± 80.9 SEM (task_totals.csv / per_animal_trials_by_task.csv)
- VDT-reversal: 81,271 trials, 368 sessions, 10 animals; mean trials/session across animals = 214.3 ± 29.7 SEM (task_totals.csv / per_animal_trials_by_task.csv)
- 2ABT: 145,169 trials, 449 sessions, 7 animals; mean trials/session across animals = 263.8 ± 61.0 SEM (task_totals.csv / per_animal_trials_by_task.csv)
- Unstable (< 5 sessions) animals: VDT 1 (Tuna, 1 session), 2ABT 1 (Coral, 1 session, 3 trials) (per_animal_trials_by_task.csv)

Caveats:
- Values are read directly from the task_overview CSVs (computed 2026-09-23 from the Drive merge preprocessed_master_merged_data_with_metadata_20260918.csv); not recomputed here.
- The '2ABT' slice in task_overview includes both 80-20 and 90-10 sessions (Task_Type == 'Reversal'); 'VDT-reversal' is WhereTask at 100-0; 'VDT' is WhatTask at any probability.
- Dots are now coloured by animal (the source figure coloured them by task); the mean ± SEM bar and open-circle convention are unchanged.

### S1_03 — Representative 2-ABT session colored by the 7 states
`section1_marmoset/figures/S1_03_example_session.svg`  (12.7 x 7.7)

One Knuckles 80-20 session (524 trials, 27 blocks; the session Fig 7a uses, chosen by the pipeline's rule 'first Knuckles session with > 150 trials'). Rows: which side carried the 80 % option per block; the 5-trial rolling accuracy the classifier consumes, with every choice marked (filled = rewarded, hollow = unrewarded; Right/Left rows); and the trial-by-trial classify_state_v7 state strip. Dashed lines mark block reversals.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig7.json`

Key numbers:
- session 2023-09-21_20230921_Knuckles_Reversal3.1, 524 trials (Fig7.json panel_a_example_session)
- states present: Exploitation, Directed Exploration, Random Exploration, Left Bias, Right Bias, Fast Adaptation, Slow Adaptation

Caveats:
- All recomputed numbers match Fig6.json / Fig7.json to 1e-4.
- 'Rolling accuracy' is the pipeline's reward-based Rolling_Accuracy (5-trial mean of Outcome_Binary, min 3 trials), i.e. the exact feature classify_state_v7 uses; the manuscript's Fig 7a legend calls it rolling accuracy.
- Choice/outcome markers are an addition to the manuscript's 3-row Fig 7a (they follow Fig 6a's marker convention).

### S1_04 — How states are defined
`section1_marmoset/figures/S1_04_state_definitions.svg`  (12.0 x 7.2)

Left: the rolling-accuracy x rolling-switch-rate plane with the regions classify_state_v7 assigns when no Bias or Adaptation label applies: Random Exploration (accuracy < 0.4, checked first), Directed Exploration (0.4 ≤ accuracy ≤ 0.6 and switch rate ≥ 0.2), Exploitation otherwise. Dots mark the values attainable with a full 5-trial window, coloured by assigned state. Right top: the side-bias rule on a rolling-P(right) number line (fires when |P(right) − expected P(right)| > 0.4; P(right) < 0.4 → Left Bias, > 0.6 → Right Bias; expected P(right) = 0.8 or 0.2 in the 2-ABT). Right bottom: the Adaptation window (first 5 trials after a reversal), labelled Fast if ≥ 3 of the 5 trials were rewarded (accuracy ≥ 0.6), else Slow.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/config.yaml (state_taxonomy.classify_updated, adaptation_window, adaptation_fast_accuracy_threshold)`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src/behavior_metrics/state_classifier.py (classify_state_v7 branch order)`

Key numbers:
- random_exploration_accuracy_threshold = 0.4 (config.yaml)
- directed_exploration_accuracy_threshold = 0.6 (config.yaml)
- directed_exploration_switch_threshold = 0.2 (config.yaml)
- bias_deviation_threshold = 0.4 (config.yaml)
- bias_prright_threshold_low = 0.4 (config.yaml)
- bias_prright_threshold_high = 0.6 (config.yaml)
- rolling_window = 5 (config.yaml)
- adaptation_window = 5 (config.yaml)
- adaptation_fast_accuracy_threshold = 0.6 (config.yaml)

Caveats:
- Rolling accuracy is reward-based (rolling mean of Outcome_Binary), per state_features.py; in the 80-20 task this is the reward rate, not P(high-prob choice).
- Bias branch exactness: in classify_state_v7 the sub-branch is 'Left Bias if P(right) < 0.4 else Right Bias' when the better side is right, and 'Right Bias if P(right) > 0.6 else Left Bias' when it is left. With expected P(right) = 0.8/0.2 (2-ABT) a deviation > 0.4 always lands in the drawn zones, so the number line is exact for the 80-20 task; for the 100-0 reconstruction (expected 1.0/0.0) the else-branches can fire for P(right) in [0.4, 0.6] -- not shown.
- Rolling features use min_periods = 3, so the first trials of a session can take values other than multiples of 0.2; the dots show the full-window values only.
- Adaptation labels are assigned only to blocks entered via a detected block transition (a session's opening block is never Adaptation), and the fast/slow label is a block-level property shared by all 5 trials of the window (state_classifier.py docstring).
- The Bias rule is evaluated before the exploration/exploitation rule; Adaptation labels pre-empt both.

### S1_05 — K-means recovers the states (PCA of the held-out test set)
`section1_marmoset/figures/S1_05_kmeans_pca.svg`  (11.4 x 6.4)

PC1 vs PC2 and PC1 vs PC3 of the 4 standardized classifier features (Signed_Deviation, Choice_Deviation, Rolling_Accuracy, Rolling_Switch_Rate), PCA and K-means (K = 4) fit on the 80-session training split and projected onto the 20-session held-out test split (n = 7,691 trials). Points are colored by K-means cluster, Hungarian-matched to the 4 rule-based states (Exploitation = internal 'Engaged', merged Exploration, Left Bias, Right Bias). Gaussian jitter sigma = 0.03 as in Fig 6b.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig6.json`

Key numbers:
- ARI train 0.848, test 0.851 (Fig6.json kmeans)
- PCA variance PC1/PC2/PC3 = 37.7%/28.3%/25.0% (Fig6.json)
- n train / test trials = 28,782 / 7,691
- trial-level agreement K-means cluster vs rule-based v3 label = 0.934

Caveats:
- All recomputed numbers match Fig6.json / Fig7.json to 1e-4.
- All 7,691 held-out trials are plotted (Fig 6b itself draws a 30-trial-per-session subsample of the same test set); SVG stayed under 8 MB so no rendering subsample was needed.
- Colored by K-means cluster identity (as the manuscript's Fig 6b legend states); the pipeline's own plot_kmeans_pca_scatter colors the same points by the rule-based Behavioral_State_v3 label instead.
- Fig 6's merged 'Exploration' state uses the Directed Exploration color (#f39c12) per poster_style.

### S1_06 — State occupancy per animal (7 states, stacked)
`section1_marmoset/figures/S1_06_occupancy_per_animal.svg`  (11.7 x 6.4)

Percent of each animal's classified trials in each of the 7 states (Unknown trials excluded from the denominator), pooled over that animal's sessions; segments >= 9 % are labeled. Animals ordered Fiona, Knuckles, Sonic, Sunflower, Zazu; n trials per animal above each bar.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig7.json`

Key numbers:
- Fiona: Exploitation 44.0%, Directed Exploration 18.8%, Random Exploration 4.2%, Left Bias 5.5%, Right Bias 3.1%, Fast Adaptation 10.5%, Slow Adaptation 13.8%
- Knuckles: Exploitation 39.0%, Directed Exploration 24.0%, Random Exploration 4.6%, Left Bias 3.5%, Right Bias 4.6%, Fast Adaptation 12.3%, Slow Adaptation 12.2%
- Sonic: Exploitation 38.6%, Directed Exploration 20.4%, Random Exploration 4.5%, Left Bias 10.5%, Right Bias 1.6%, Fast Adaptation 12.3%, Slow Adaptation 12.2%
- Sunflower: Exploitation 36.5%, Directed Exploration 28.2%, Random Exploration 4.8%, Left Bias 2.1%, Right Bias 4.5%, Fast Adaptation 12.6%, Slow Adaptation 11.3%
- Zazu: Exploitation 38.1%, Directed Exploration 20.7%, Random Exploration 3.4%, Left Bias 3.2%, Right Bias 10.6%, Fast Adaptation 11.6%, Slow Adaptation 12.5%
- n classified trials = 36,473 (Unknown = 200)

Caveats:
- All recomputed numbers match Fig6.json / Fig7.json to 1e-4.
- Stacking order follows poster_style.STATES_7 (Exploitation at the bottom, Adaptation states on top), not Fig 7h's internal order.

### S1_07a — Win-stay and lose-switch probability by state
`section1_marmoset/figures/S1_07a_win_stay_lose_switch.svg`  (10.2 x 6.2)

Per state: P(stay | previous same-state trial rewarded) and P(switch | previous same-state trial unrewarded), computed per animal on that animal's state-filtered trial sequence (pipeline win_stay_lose_switch_by_state, min 3 trials per animal/bucket). Bars = mean +/- SEM across 5 animals; open circles = individual animals; dashed line = 0.5.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig7.json`

Key numbers:
- win-stay Exploitation 0.947 +/- 0.009
- win-stay Directed Exploration 0.769 +/- 0.015
- win-stay Random Exploration 0.650 +/- 0.033
- win-stay Left Bias 0.824 +/- 0.011
- win-stay Right Bias 0.768 +/- 0.050
- win-stay Fast Adaptation 0.880 +/- 0.010
- win-stay Slow Adaptation 0.865 +/- 0.012
- lose-switch Exploitation 0.071 +/- 0.017
- lose-switch Directed Exploration 0.377 +/- 0.038
- lose-switch Random Exploration 0.405 +/- 0.030
- lose-switch Left Bias 0.348 +/- 0.021
- lose-switch Right Bias 0.308 +/- 0.026
- lose-switch Fast Adaptation 0.402 +/- 0.037
- lose-switch Slow Adaptation 0.259 +/- 0.033

Caveats:
- All recomputed numbers match Fig6.json / Fig7.json to 1e-4.
- Lose-switch here (Fig 7e definition: previous trial within the state-filtered sequence) differs from S1_07c's x-axis (Fig 7b definition: next chronological trial after a loss).

### S1_07b — Q-value violation rate by state
`section1_marmoset/figures/S1_07b_violation_rate.svg`  (10.0 x 6.8)

Fraction of trials on which the animal chose the option with the lower fitted sticky-Q value (ties excluded), per state. Light dots = sessions (jittered), black circles = animal means, black bar = mean of the 5 animal means; dashed line = 0.5. Q-values from the per-animal sticky Q-learning fit (alpha, beta, kappa) run forward within session.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig7.json`

Key numbers:
- Exploitation 0.142 +/- 0.014
- Directed Exploration 0.332 +/- 0.011
- Random Exploration 0.493 +/- 0.018
- Left Bias 0.605 +/- 0.019
- Right Bias 0.582 +/- 0.027
- Fast Adaptation 0.397 +/- 0.012
- Slow Adaptation 0.300 +/- 0.009
- sticky-Q params Fiona: alpha 0.589, beta 1.458, kappa 1.438
- sticky-Q params Knuckles: alpha 0.700, beta 1.201, kappa 1.102
- sticky-Q params Sonic: alpha 0.836, beta 0.827, kappa 1.463
- sticky-Q params Sunflower: alpha 0.875, beta 1.347, kappa 0.830
- sticky-Q params Zazu: alpha 0.701, beta 0.764, kappa 1.470

Caveats:
- All recomputed numbers match Fig6.json / Fig7.json to 1e-4.

### S1_07c — States in lose-switch x Q-alignment space
`section1_marmoset/figures/S1_07c_state_space.svg`  (12.2 x 6.7)

Each state placed by its lose-switch probability (x: P(next trial switches | this trial unrewarded), per session then per animal) and its Q-value alignment (y: P(right | Q_right > Q_left) - P(right | Q_left > Q_right), per session then per animal). Error bars = SEM across 5 animals in both directions.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig7.json`

Key numbers:
- Exploitation: lose-switch 0.249 +/- 0.043, alignment 0.672 +/- 0.038
- Directed Exploration: lose-switch 0.320 +/- 0.037, alignment 0.351 +/- 0.018
- Random Exploration: lose-switch 0.375 +/- 0.034, alignment 0.069 +/- 0.056
- Left Bias: lose-switch 0.456 +/- 0.036, alignment 0.126 +/- 0.012
- Right Bias: lose-switch 0.437 +/- 0.032, alignment 0.116 +/- 0.038
- Fast Adaptation: lose-switch 0.405 +/- 0.034, alignment 0.225 +/- 0.019
- Slow Adaptation: lose-switch 0.299 +/- 0.036, alignment 0.404 +/- 0.021

Caveats:
- All recomputed numbers match Fig6.json / Fig7.json to 1e-4.
- Random Exploration's alignment SEM is wide (+/- 0.056 around 0.069); Left and Right Bias overlap near (0.45, 0.12) -- identified by color + legend.

### S1_08 — Trial-to-trial transition matrix (5 non-adapting states)
`section1_marmoset/figures/S1_08_transition_matrix.svg`  (8.9 x 7.9)

Row-normalized P(state on trial t+1 | state on trial t) over all consecutive trial pairs within a session in which both trials are one of the 5 non-adapting states, pooled across animals and sessions (n = 25,758 pairs). Single-hue sequential colormap; cells annotated to 2 decimals, diagonal in bold.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig7.json`

Key numbers:
- self-transition Exploitation 0.900
- self-transition Directed Exploration 0.685
- self-transition Random Exploration 0.498
- self-transition Left Bias 0.740
- self-transition Right Bias 0.756
- Random -> Directed 0.371; Directed -> Exploit 0.201; Left <-> Right Bias direct = 0.000 / 0.000

Caveats:
- All recomputed numbers match Fig6.json / Fig7.json to 1e-4.
- Pooled across animals (as the manuscript's Fig 7d legend specifies), not per-animal averaged.
- Fig 7d uses a diverging RdBu_r colormap; replaced here with a white -> dark sequential ramp because the quantity is a probability.

### S1_09 — State occupancy, 80-20 vs 100-0 (excluding Adaptation trials)
`section1_marmoset/figures/S1_09_occupancy_8020_vs_1000.svg`  (12.0 x 5.6)

Fig 8 panel c rebuilt at poster scale: one panel per non-Adaptation state; the proportion of non-Adaptation trials each animal spent in that state under 80-20 (blue circles) and 100-0 (red squares), paired by grey lines (n = 5 marmosets). Denominator = trials in the 5 non-Adaptation states only. Stars from paired t-tests across animals.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/notebooks/Fig8.ipynb (cells 3, 5, 13: data path reproduced)`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/_source_archive/data_snapshots/100_reversal_data_only.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig8.json (panel_c_state_proportions)`

Key numbers:
- Exploit: mean proportion 80-20 = 0.518 -> 100-0 = 0.728; paired t = -14.86, p = 0.00012 (***) [recomputed via cross_condition.compare_state_proportions; Fig8.json panel_c: 0.518 -> 0.728, p = 0.00012]
- Directed Exploration: mean proportion 80-20 = 0.296 -> 100-0 = 0.111; paired t = 8.19, p = 0.0012 (**) [recomputed via cross_condition.compare_state_proportions; Fig8.json panel_c: 0.296 -> 0.111, p = 0.0012]
- Random Exploration: mean proportion 80-20 = 0.057 -> 100-0 = 0.003; paired t = 16.84, p = 7.3e-05 (***) [recomputed via cross_condition.compare_state_proportions; Fig8.json panel_c: 0.057 -> 0.003, p = 7.3e-05]
- Left Bias: mean proportion 80-20 = 0.065 -> 100-0 = 0.084; paired t = -0.66, p = 0.55 (ns) [recomputed via cross_condition.compare_state_proportions; Fig8.json panel_c: 0.065 -> 0.084, p = 0.55]
- Right Bias: mean proportion 80-20 = 0.064 -> 100-0 = 0.074; paired t = -0.44, p = 0.68 (ns) [recomputed via cross_condition.compare_state_proportions; Fig8.json panel_c: 0.064 -> 0.074, p = 0.68]
- 80-20: 36,673 trials / 100 sessions; 100-0: 12,791 trials / 349 pseudo-sessions (Fig8.json)

Caveats:
- 100-0 data are the Fig 8 reconstruction: raw 100-0 reversal sessions split into pseudo-sessions at cued transitions (cross_condition.build_100_0_features_df); rolling features are computed within pseudo-sessions.
- Denominator excludes Fast/Slow Adaptation trials (and 'Unknown' trials with undefined rolling features), per the Fig 8c legend.
- Random/Directed Exploration branch order (Random checked first) is the pipeline's documented, still-open methodological choice (state_classifier.py docstring).
- Per-panel y-axes have different scales (each starts at 0).

### S1_10 — State occupancy across reward probability (100-0, 90-10, 80-20)
`section1_marmoset/figures/S1_10_occupancy_by_reward_probability.svg`  (12.0 x 6.4)

One panel per state (5-state classifier, no Adaptation state): per-animal occupancy (coloured lines, 5 marmosets) at 100-0, 90-10 and 80-20 with the across-animal mean ± SEM in black. Values read from the RA6_9010_vs_8020 occupancy table (classify_state_updated_noAdapting with marmoset thresholds, the same classifier used for the mouse comparison), uncued sessions.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/occupancy_marmoset.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/manifest.json (occupancy_marmoset, marmoset_test_*, session_trial_counts_marmoset)`

Key numbers:
- Exploitation: 100-0 = 0.637 ± 0.013, 90-10 = 0.524 ± 0.009, 80-20 = 0.437 ± 0.015 (mean ± SEM across 5 animals, occupancy_marmoset.csv)
- Directed Exploration: 100-0 = 0.111 ± 0.007, 90-10 = 0.170 ± 0.011, 80-20 = 0.285 ± 0.020 (mean ± SEM across 5 animals, occupancy_marmoset.csv)
- Random Exploration: 100-0 = 0.004 ± 0.001, 90-10 = 0.012 ± 0.001, 80-20 = 0.063 ± 0.003 (mean ± SEM across 5 animals, occupancy_marmoset.csv)
- Left Bias: 100-0 = 0.127 ± 0.008, 90-10 = 0.146 ± 0.012, 80-20 = 0.115 ± 0.026 (mean ± SEM across 5 animals, occupancy_marmoset.csv)
- Right Bias: 100-0 = 0.122 ± 0.006, 90-10 = 0.147 ± 0.005, 80-20 = 0.100 ± 0.015 (mean ± SEM across 5 animals, occupancy_marmoset.csv)
- RA6 manifest 100-0 -> 90-10 Exploitation: mean delta = -0.112, paired t p = 0.00085 (manifest.json marmoset_test_1000_to_9010)
- RA6 manifest 100-0 -> 90-10 Directed Exploration: mean delta = +0.059, paired t p = 0.0033 (manifest.json marmoset_test_1000_to_9010)
- RA6 manifest 100-0 -> 90-10 Random Exploration: mean delta = +0.008, paired t p = 0.0014 (manifest.json marmoset_test_1000_to_9010)
- RA6 manifest 100-0 -> 90-10 Left Bias: mean delta = +0.019, paired t p = 0.039 (manifest.json marmoset_test_1000_to_9010)
- RA6 manifest 100-0 -> 90-10 Right Bias: mean delta = +0.026, paired t p = 0.016 (manifest.json marmoset_test_1000_to_9010)
- RA6 manifest 90-10 -> 80-20 Exploitation: mean delta = -0.088, paired t p = 0.0033 (manifest.json marmoset_test_9010_to_8020)
- RA6 manifest 90-10 -> 80-20 Directed Exploration: mean delta = +0.116, paired t p = 0.00028 (manifest.json marmoset_test_9010_to_8020)
- RA6 manifest 90-10 -> 80-20 Random Exploration: mean delta = +0.051, paired t p = 0.00017 (manifest.json marmoset_test_9010_to_8020)
- RA6 manifest 90-10 -> 80-20 Left Bias: mean delta = -0.031, paired t p = 0.21 (manifest.json marmoset_test_9010_to_8020)
- RA6 manifest 90-10 -> 80-20 Right Bias: mean delta = -0.048, paired t p = 0.039 (manifest.json marmoset_test_9010_to_8020)
- Sessions / trials per condition (manifest session_trial_counts_marmoset): 100-0: 82 sessions, 26,322 trials; 90-10: 118 sessions, 37,952 trials; 80-20: 180 sessions, 66,178 trials

Caveats:
- Values are read from the RA6 analysis CSV, not recomputed here; the CSV matches manifest.json's occupancy_marmoset records exactly.
- This 5-state classifier has no Adaptation state (all trials classified), so occupancies are not directly comparable with S1_09's non-Adaptation denominator from the 7-state classifier.
- The 100-0 condition here is the mixed 100-0 snapshot used by RA6 (filtered_df_Reversal_100-0_mixed_100), not the Fig 8 pseudo-session reconstruction.
- Per-panel y-axes have different scales (each starts at 0).

### S1_11 — Switching after consecutive losses in Exploitation
`section1_marmoset/figures/S1_11_switch_vs_losses_exploitation.svg`  (7.5 x 6.4)

Fig 8 panel e at poster scale: probability of switching on an Exploitation trial as a function of the number of consecutive losses immediately preceding it (within the Exploitation-filtered trial sequence), 80-20 (blue dashed, circles) vs 100-0 (red solid, squares). Points = mean across animals, error bars = SEM (n = 5); open markers are streak lengths reached by fewer than 5 animals.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/notebooks/Fig8.ipynb (cell 17)`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src/behavior_metrics/cross_condition.py (switch_vs_consecutive_losses)`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/outputs/values_manifests/Fig8.json (panel_e_switch_vs_streak)`

Key numbers:
- 80-20, 0 consecutive losses: P(switch) = 0.054 ± 0.009 SEM, n = 5 animals (recomputed; Fig8.json panel_e 0.054)
- 80-20, 1 consecutive losses: P(switch) = 0.075 ± 0.018 SEM, n = 5 animals (recomputed; Fig8.json panel_e 0.075)
- 80-20, 2 consecutive losses: P(switch) = 0.041 ± 0.009 SEM, n = 5 animals (recomputed; Fig8.json panel_e 0.041)
- 80-20, 3 consecutive losses: P(switch) = 0.067 ± 0.067 SEM, n = 5 animals (recomputed; Fig8.json panel_e 0.067)
- 80-20, 4 consecutive losses: P(switch) = 0.000 ± nan SEM, n = 1 animals (recomputed; Fig8.json panel_e 0.000)
- 100-0, 0 consecutive losses: P(switch) = 0.060 ± 0.008 SEM, n = 5 animals (recomputed; Fig8.json panel_e 0.060)
- 100-0, 1 consecutive losses: P(switch) = 0.387 ± 0.029 SEM, n = 5 animals (recomputed; Fig8.json panel_e 0.387)
- 100-0, 2 consecutive losses: P(switch) = 0.000 ± 0.000 SEM, n = 2 animals (recomputed; Fig8.json panel_e 0.000)

Caveats:
- Algorithm (as in Fig8.ipynb / cross_condition.switch_vs_consecutive_losses, corrected 2026-09-17): trials are filtered to Exploitation FIRST, the loss streak is counted within that filtered subsequence per (animal, session) -- gaps from other-state trials are closed, not streak-resetting -- and the filtered trial's own PhysicalSwitch is the outcome. The Fig8_3cond notebook's markdown caveat describes the pre-correction behaviour of this function; the current function reproduces Fig8.json exactly.
- Streak lengths with few animals are unstable: 80-20 at 4 losses has n = 1 animal (SEM undefined, drawn without error bar); 100-0 at 2 losses has n = 2 (both 0). 100-0 streaks beyond 2 do not occur in Exploitation because a loss in 100-0 means the animal chose the unrewarded option.
- Streaks are capped at max_consecutive_losses = 4 (config.yaml fig8).

Builder notes:
- manifest_core.json: Data path = Fig6.ipynb / Fig7.ipynb via Final_Paper_Pipeline/src on the 80-20 snapshot (36,673 trials, 100 sessions, 5 animals). State distribution: Exploit 14,167, Directed Exploration 8,527, Adapting (slow) 4,448, Adapting (fast) 4,410, Left Bias 1,728, Random Exploration 1,625, Right Bias 1,568, Unknown 200. All checked numbers reproduce Fig6.json/Fig7.json. Intermediates cached in /Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/poster_2026_states_lifespan/section1_marmoset/cache.
- manifest_predictability.json: S1_09 and S1_11 re-run the Fig 8 pipeline (classify_state_v7 on the 80-20 snapshot and the 100-0 pseudo-session reconstruction) and reproduce Fig8.json; S1_10 plots the RA6 occupancy CSV.
- manifest_task.json: S1_01 is a drawn schematic; S1_02 restyles existing CSV content; S1_04 encodes the config.yaml thresholds and classify_state_v7 branch order without recomputation.

## Section 2 — The same classifier applied to mice

Scripts: `section2_mouse/build_section2_comparison.py`, `section2_mouse/build_section2_core.py`

### S2_01 — Block lengths across the three datasets
`section2_mouse/figures/S2_01_block_lengths.svg`  (10.1 x 7.3)

Three stacked histograms (fraction of blocks per log-spaced bin) of block length for the marmoset 2-ABT data, Celia Beron's 6 mice and the WCL 7-mouse cohort, on a shared log x. Dashed line = median. Each row's title carries its dataset size (animals / sessions / trials) and the number of blocks in the histogram.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/block_lengths_marmoset.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/block_lengths_mouse.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/matched_volatility_cohort1/block_lengths_wcl.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/session_trial_counts_marmoset.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/session_trial_counts_mouse.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/matched_volatility_cohort1/session_trial_counts_wcl.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/manifest.json`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/matched_volatility_cohort1/manifest.json`

Key numbers:
- Marmoset: median block 20, mean 20.0, max 35, 6,665 blocks; 5 animals / 380 sessions / 130,452 trials (block_lengths_marmoset.csv; session_trial_counts_*.csv)
- Mouse (Beron): median block 33, mean 47.5, max 447, 8,060 blocks; 6 mice / 525 sessions / 378,351 trials (block_lengths_mouse.csv; session_trial_counts_*.csv)
- Mouse (WCL): median block 27, mean 27.8, max 66, 3,919 blocks; 7 mice / 238 sessions / 108,416 trials (block_lengths_wcl.csv (90-10 & 80-20 only); session_trial_counts_*.csv)

Caveats:
- x axis is log-scaled (Beron blocks run 1-447 trials; marmoset blocks are a fixed 20) and each row has its own y (fraction of blocks) because the marmoset distribution is a spike at 20 that would flatten the mouse rows in a single overlay.
- WCL row uses the 90-10 and 80-20 sessions only (3,919 blocks, median 27), matching the cohort manifest's block_length_summary (count 3919, median 27). The 22 WCL 100-0 shaping sessions (98 blocks, incl. one 409-trial anomalous block) are excluded, so the dataset size shown is 238 sessions / 108,416 trials rather than the 260 sessions / 112,752 trials of the full WCL file.
- Marmoset counts include all three uncued conditions (100-0, 90-10, 80-20) exactly as in RA6 session_trial_counts_marmoset.csv (380 sessions / 130,452 trials; 6,665 blocks after the manifest's 352 BlockCount-glitch trials were dropped). Marmoset block lengths >20 (max 35) are a handful of 100-0 sessions only.
- Beron 6 mice / 525 sessions / 378,351 trials verified against session_trial_counts_mouse.csv and the RA6 manifest (block_length_mouse_summary: n 8060, median 33, max 447).

### S2_02 — Representative mouse session, 5 states
`section2_mouse/figures/S2_02_mouse_example_session.svg`  (11.2 x 6.9)

One Beron mouse session (m6_10: mouse m6, 90-10, 456 trials) in the Fig 7a / S1_03 layout: high-probability side per block (top), choice raster with rewarded vs unrewarded trials, rolling 5-trial accuracy with block transitions dashed, and the trial-by-trial state strip from classify_state_updated_noAdapting with the marmoset thresholds (canonical state colors).

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/outputs/marmoset_thresholds/df_classified.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/run_pipeline.py`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/run_pipeline_marmoset.py`

Key numbers:
- Session m6_10 (mouse m6, condition 90-10): 456 trials, 15 blocks (df_classified.csv, marmoset thresholds)
- Exploitation: 301 trials (66.0%) (df_classified.csv)
- Directed Exploration: 39 trials (8.6%) (df_classified.csv)
- Random Exploration: 8 trials (1.8%) (df_classified.csv)
- Left Bias: 42 trials (9.2%) (df_classified.csv)
- Right Bias: 64 trials (14.0%) (df_classified.csv)
- Unknown (first trials, rolling window not yet filled): 2 trials, drawn light grey (df_classified.csv)

Caveats:
- Mouse rolling accuracy is P(chose the high-probability side) over the trailing 5-trial window (run_pipeline.py add_rolling_features: rolling mean of High_Prob = Decision==Target), whereas the marmoset pipeline's Rolling_Accuracy is the rolling reward rate (run_pipeline_marmoset.py: rolling mean of Outcome_Binary). Under 90-10 the two differ on ~10% of trials; the classifier thresholds (marmoset set) are applied to each species' own definition.
- Left/Right labels follow the pipeline convention Decision 1 = right (Rolling_PRight = rolling mean of Decision), which is what the Left Bias / Right Bias state names rest on; the Beron CSV does not document the physical port mapping (see cross_species_comparison/README.md).
- Session auto-selected as the 300-500-trial Beron session with all five states present and the most Random Exploration trials (8); 15 such sessions exist, 14 of them 90-10. The only 80-20 candidate (m2_77, 467 trials) has 2 Random Exploration trials; pass --session m2_77 to render it instead.
- Trial numbering in df_classified.csv starts at 11 for every session (the Beron export omits the first 10 trials); the x axis is the trial index within the exported session.
- Block colors alternate (Fig 7a convention) and the bar sits at the block's high-probability side; blocks are not numbered (15 blocks in 456 trials would not fit poster-size text).

### S2_03 — K-means recovers the same states in mice
`section2_mouse/figures/S2_03_mouse_kmeans_pca.svg`  (11.8 x 6.0)

PCA projection of the held-out test trials' 4-feature behavioral space (signed deviation, choice deviation, rolling accuracy, rolling switch rate), PC1 vs PC2 (left) and PC1 vs PC3 (right), colored by K-means (K=4) cluster mapped to state. Adjusted Rand index between clusters and the rule-based labels (train / test) in the title. Recomputed with the Final Paper Pipeline's run_kmeans_validation on the Beron data via mouse_kmeans_pca_validation.py's steps.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/celia_beron_bandit_data.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/mouse_kmeans_pca_validation.py`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/run_pipeline.py`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src/behavior_metrics/state_clustering.py`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline/src/behavior_metrics/state_classifier.py`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison/outputs/mouse_calibrated_thresholds/kmeans_pca_validation_manifest.json`; `section2_mouse/cache/S2_03_kmeans_pca_result.pkl`

Key numbers:
- ARI train 0.853, test 0.855 (recomputed; manifest 0.853 / 0.855) (kmeans_pca_validation_manifest.json)
- PC variance explained 52.5% / 25.1% / 20.5% (manifest 52.5% / 25.1% / 20.5%)
- 6 mice, 525 sessions, 378,351 trials; train 303,093 / test 74,208 trials (80/20 session split, seed 42)
- Points plotted: 3,150 = up to 30 trials per held-out test session (pipeline's own pca_plot_subsample_per_session); 105 test sessions
- Fraction of plotted points whose K-means cluster equals the rule-based classify_state_v3 label: 0.937
- K used = 4 (silhouette/BIC best k over 2-8 = 8/8, as in the manifest)

Caveats:
- Points are colored by K-means cluster identity (Hungarian-matched to Exploitation / Exploration / Left Bias / Right Bias) as the spec asks; the manuscript's plot_kmeans_pca_scatter colors the same subsample by the rule-based classify_state_v3 label. The two agree on 93.7% of plotted points.
- Target labels are classify_state_v3 (4 states; Exploration not split into Directed/Random) with the mouse_calibrated threshold mapping documented in mouse_kmeans_pca_validation.py; this is the mouse equivalent of Fig 6b, not the 5-state marmoset-threshold classifier used in S2_02/S2_04.
- Points shown are the pipeline's own 30-per-test-session subsample with sigma=0.03 Gaussian jitter (seed 42); ARI and PCA variance are computed on all trials, not the subsample.
- No additional subsampling was needed (SVG < 8 MB).
- Recomputed ARI and PC variances reproduce kmeans_pca_validation_manifest.json to 6 decimals.

### S2_04 — State occupancy across reward probability, both species
`section2_mouse/figures/S2_04_occupancy_by_reward_probability.svg`  (12.0 x 7.4)

2 x 5 grid: rows = marmoset (100-0 -> 90-10 -> 80-20) and Beron mouse (90-10 -> 80-20 -> 70-30), columns = the five states. Thin colored lines are individual animals (canonical animal colors), black = mean +/- SEM across animals; y is percent of classified trials with limits shared within each column.

Data: `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/occupancy_marmoset.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/occupancy_mouse.csv`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/manifest.json`; `/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/lib.py`

Key numbers:
- Marmoset Exploitation mean % (SEM): 100-0 63.7 (1.3), 90-10 52.4 (0.9), 80-20 43.7 (1.5) (occupancy_marmoset.csv)
- Marmoset Directed Exploration mean % (SEM): 100-0 11.1 (0.7), 90-10 17.0 (1.1), 80-20 28.5 (2.0) (occupancy_marmoset.csv)
- Marmoset Random Exploration mean % (SEM): 100-0 0.4 (0.1), 90-10 1.2 (0.1), 80-20 6.3 (0.3) (occupancy_marmoset.csv)
- Marmoset Left Bias mean % (SEM): 100-0 12.7 (0.8), 90-10 14.6 (1.2), 80-20 11.5 (2.6) (occupancy_marmoset.csv)
- Marmoset Right Bias mean % (SEM): 100-0 12.2 (0.6), 90-10 14.7 (0.5), 80-20 10.0 (1.5) (occupancy_marmoset.csv)
- Mouse Exploitation mean % (SEM): 90-10 78.6 (0.7), 80-20 76.1 (0.7), 70-30 66.4 (1.0) (occupancy_mouse.csv)
- Mouse Directed Exploration mean % (SEM): 90-10 5.8 (0.4), 80-20 5.1 (0.6), 70-30 5.2 (0.8) (occupancy_mouse.csv)
- Mouse Random Exploration mean % (SEM): 90-10 0.2 (0.0), 80-20 0.3 (0.0), 70-30 0.5 (0.0) (occupancy_mouse.csv)
- Mouse Left Bias mean % (SEM): 90-10 7.9 (0.2), 80-20 9.0 (0.5), 70-30 13.0 (2.2) (occupancy_mouse.csv)
- Mouse Right Bias mean % (SEM): 90-10 7.5 (0.1), 80-20 9.5 (0.8), 70-30 14.9 (3.0) (occupancy_mouse.csv)
- CSV vs RA6 manifest.json occupancy rows: max |diff| marmoset 9.89e-17, mouse 9.71e-17

Caveats:
- Occupancy = fraction of a given animal's trials in each state, pooled over that animal's sessions in the condition, with the denominator restricted to the five classified states (Unknown trials excluded; RA6 lib.occupancy_by_id_condition). Means are the unweighted mean across animals and SEM uses n-1.
- The 5-state classifier (classify_state_updated_noAdapting, marmoset thresholds) and 5-trial rolling features are identical across species, but rolling accuracy is P(high-prob choice) for mice and reward rate for marmosets (see S2_02 caveats).
- Shared y limits per column (state), so Random Exploration (max ~7%) is on its own scale; the mouse 70-30 point for m6 rests on only 6 sessions (flagged unstable=False in the manifest, but the smallest cell).
- Marmoset 100-0 and 90-10 sessions here are the uncued-reversal sessions used in the RA6 analysis (cued 100-0 VDT sessions excluded), 5 cohort marmosets only.
- The RA6 manifest stores per-animal occupancy rows, not condition means; the means above were computed from those rows and the CSVs match the manifest rows exactly.
- x tick labels give the better option's reward probability only (100 / 90 / 80 for marmoset = the 100-0, 90-10, 80-20 conditions; 90 / 80 / 70 for mouse = 90-10, 80-20, 70-30) because the full 'xx-yy' names did not fit three-abreast at 18 pt in a 5-column grid; the worse option is always the complement.

### S2_05 — Exploitation falls at every uncertainty step
`section2_mouse/figures/S2_05_exploitation_delta_four_arms.svg`  (10.62 x 5.85)

Per-animal change in Exploitation occupancy (proportion of trials, 5-state classifier with marmoset thresholds) across four reward-probability steps: marmoset 100-0 -> 90-10 and 90-10 -> 80-20 (n = 5), Beron mouse 90-10 -> 80-20 and 80-20 -> 70-30 (n = 6). One dot per animal (manuscript animal palette, named in the two legends 'Marmoset (n = 5)' / 'Beron mouse (n = 6)'), bar = group mean, error bar = SEM (ddof = 1), zero line; mean delta printed above each arm; species group labels 'Marmoset' / 'Beron mouse' under the arms. Every individual in every arm is negative.

Data: `analyses/RA6_9010_vs_8020/paired_marmoset_1000_9010_deltas.csv`; `analyses/RA6_9010_vs_8020/paired_marmoset_9010_8020_deltas.csv`; `analyses/RA6_9010_vs_8020/paired_mouse_9010_8020_deltas.csv`; `analyses/RA6_9010_vs_8020/paired_mouse_8020_7030_deltas.csv`; `analyses/RA6_9010_vs_8020/manifest.json (marmoset_test_*, mouse_test_* mean_delta cross-check)`

Key numbers:
- Marmoset 100-0 -> 90-10: mean delta Exploitation -0.112 (SEM 0.013, 5/5 negative) [paired_marmoset_1000_9010_deltas.csv]
- Marmoset 90-10 -> 80-20: -0.088 (SEM 0.014, 5/5 negative) [paired_marmoset_9010_8020_deltas.csv]
- Beron mouse 90-10 -> 80-20: -0.025 (SEM 0.005, 6/6 negative) [paired_mouse_9010_8020_deltas.csv]
- Beron mouse 80-20 -> 70-30: -0.097 (SEM 0.005, 6/6 negative) [paired_mouse_8020_7030_deltas.csv]
- All four means match RA6 manifest.json mean_delta to <1e-9 (expected -0.112, -0.088, -0.025, -0.097)

Caveats:
- Deltas are read from the RA6 analysis's own paired-delta CSVs; nothing recomputed from trials.
- Marmoset 100-0 sessions are the uncued VDT-with-reversal sessions; 100-0 is not a matched step for mice (Beron mice have no 100-0), and 70-30 has no marmoset counterpart.
- Occupancy denominator is all classified trials of the 5-state (no-Adapting) classifier, as in RA6, not the manuscript's 7-state Fig 7 denominator.
- Wilcoxon p for n = 5 cannot go below 0.0625; the RA6 manifest reports p_ttest 0.0009 / 0.003 (marmoset arms) and 0.003 / 8e-6 (mouse arms). Not printed on the figure.
- Dot colors are the manuscript animal palette (poster_style MARMOSET_COLORS / BERON_MOUSE_COLORS), the same per-animal colors used for the lines in S2_04. Several hues coincide with state colors (Sunflower and m6 = Exploitation teal, m4 = Directed Exploration orange, m1 = Right Bias red, Zazu/m3 close to Left Bias blue); the in-figure legend names each dot, and the poster caption should say dots are individual animals. Kept by design for consistency with S2_04 (QA minor, optional).
- QA fix (2026-10-02): the marmoset animal legend was previously registered twice on the figure (fig.legend + fig.add_artist), duplicating every legend text/marker in the SVG; the add_artist call was removed and the SVG now contains each legend entry once.

### S2_05b — Side bias and Directed exploration deltas, four arms
`section2_mouse/figures/S2_05b_bias_directed_delta_four_arms.svg`  (11.90 x 5.70)

Same four arms and same style as S2_05, two panels: change in pooled side-bias occupancy (Left Bias + Right Bias, Bias_Total) and change in Directed Exploration occupancy. Shows the species divergence at the matched 90-10 -> 80-20 step as deltas: marmosets lose bias and gain directed exploration; mice gain bias and leave directed exploration flat. Marmoset n = 5, Beron mouse n = 6 (legend patches 'Marmoset (n = 5)' / 'Beron mouse (n = 6)', group labels 'Marmoset' / 'Beron mouse'); per-animal dots use the animal palette, bars species color.

Data: `analyses/RA6_9010_vs_8020/paired_marmoset_1000_9010_deltas.csv`; `analyses/RA6_9010_vs_8020/paired_marmoset_9010_8020_deltas.csv`; `analyses/RA6_9010_vs_8020/paired_mouse_9010_8020_deltas.csv`; `analyses/RA6_9010_vs_8020/paired_mouse_8020_7030_deltas.csv`

Key numbers:
- Bias_Total: marmoset 100-0->90-10 +0.045 (SEM 0.007); marmoset 90-10->80-20 -0.079 (0.008, 5/5 negative); Beron mouse 90-10->80-20 +0.031 (0.004, 6/6 positive); Beron mouse 80-20->70-30 +0.094 (0.010, 6/6 positive) [paired_*_deltas.csv]
- Directed Exploration: marmoset 100-0->90-10 +0.059 (0.009); marmoset 90-10->80-20 +0.116 (0.010, 5/5 positive); Beron mouse 90-10->80-20 -0.007 (0.005, 2 pos / 4 neg); Beron mouse 80-20->70-30 +0.001 (0.009, 4 pos / 2 neg) [paired_*_deltas.csv]
- All eight means match RA6 manifest.json mean_delta to <1e-9

Caveats:
- Same denominator and session-selection caveats as S2_05.
- Bias_Total is the pooled Left+Right Bias occupancy; the marmoset 90-10->80-20 drop is carried mainly by Right Bias (-0.048) with Left Bias not significant (-0.031, p_ttest 0.21) per RA6 manifest.
- Mouse Directed Exploration deltas are near zero and not significant (p_ttest 0.20 and 0.94, RA6 manifest); the figure plots them without stars.
- Dots are colored by animal with the same palette as S2_05 (which carries the animal-name legend); this figure has only the species legend, so place it next to S2_05 or state in the caption that dots are individual animals. Some animal hues coincide with state colors (see S2_05 caveat).

### S2_06 — Exploitation lost to exploration or to side bias?
`section2_mouse/figures/S2_06_bias_vs_exploration_axis.svg`  (10.59 x 7.20)

Per-animal change in pooled side-bias occupancy (x) vs change in Directed Exploration occupancy (y) at 90-10 -> 80-20: marmoset (n = 5, circles), Beron mouse (n = 6, filled squares), WCL volatility-matched mouse cohort (n = 7, open squares); the Beron 80-20 -> 70-30 step is added as triangles with an arrow from each mouse's 90-10 -> 80-20 point, exactly as in the RA6 figure. Error bars are each animal's bootstrap 95% CI (1000 session resamples, RA6 run_bootstrap.py). Dashed unity line: above = more reallocation into exploration than bias (marmoset-like), below = more into bias (mouse-like); the two quadrant labels sit just right of the x = 0 line ('above unity: exploration gains' top, 'below unity: side bias gains' in the empty lower-right quadrant), clear of the diagonal. Equal aspect; legend of four marker handles to the right.

Data: `analyses/RA6_9010_vs_8020/mouse_vs_marmoset_axis_points.csv (built by the RA6 notebook from bootstrap_per_id_marmoset.csv, bootstrap_per_id_mouse.csv, bootstrap_per_id_mouse_8020_7030.csv and cross_species_comparison/matched_volatility_cohort1/bootstrap_per_id_wcl.csv)`; `analyses/RA6_9010_vs_8020/plotting.py plot_mouse_vs_marmoset_axis (unity line, arrows, connect_pairs logic reproduced)`

Key numbers:
- Marmoset: mean dBias -0.079, mean dDirected +0.115 (0.1155), 5/5 above unity [mouse_vs_marmoset_axis_points.csv boot_mean]
- Beron mouse 90-10->80-20: mean dBias +0.031, mean dDirected -0.007, 0/6 above unity
- Beron mouse 80-20->70-30: mean dBias +0.094, mean dDirected +0.001, 0/6 above unity
- WCL mouse 90-10->80-20: mean dBias +0.047, mean dDirected +0.007 (0.0066), 0/7 above unity
- All four group means recomputed from the CSV in-script and stored in computed_numbers_comparison.json (S2_06)

Caveats:
- Point estimates in the CSV are bootstrap means (boot_mean), not the raw paired deltas, so they differ from S2_05b by <0.002 per animal (e.g. marmoset mean dDirected +0.1155 here vs +0.1156 raw).
- WCL cohort: all sessions under DCZ or saline and ~half the mice carry an active DREADD (virus group inferred, not confirmed); DCZ and saline sessions and both 90-10/80-20 rounds pooled per the author's 2026-09-22 decision. First look, not the reference third arm (matched_volatility_cohort1/README.md).
- The 80-20 -> 70-30 arm plots a different step on the same axes; its arrows show within-mouse continuation, not a matched cross-species comparison.
- Species colors (poster palette) replace the RA6 figure's blue/red/green; the WCL cohort is distinguished from Beron mice by open markers, not color.
- The mouse cluster (x 0.02-0.10) is inherently dense: to keep the six Beron squares legible, the WCL cohort's CI bars are drawn thinner and lighter (linewidth 0.9, alpha 0.45, vs 1.4 / 0.9 for the other arms) and the 70-30 arrows at alpha 0.4; the CI values themselves are unchanged. Individual WCL points still overlap the Beron squares and arrows.
- QA fix (2026-10-02): the 'below unity' label previously sat on the unity diagonal at (-0.118, -0.103); moved to (0.01, -0.10) in the empty lower-right quadrant.

### S2_07 — Sticky Q-learning fits by reward probability
`section2_mouse/figures/S2_07_sticky_q_params_by_condition.svg`  (11.77 x 6.44)

Three panels (alpha learning rate, beta inverse temperature, kappa choice stickiness) from the cross_species_comparison sticky Q-learning fit (run_pipeline.fit_sticky_model, L-BFGS-B, bounds alpha [1e-4, 1-1e-4], beta [1e-3, 50], kappa [-10, 10]) fitted per animal per condition. Marmoset (n = 5 cohort animals) at 100-0 / 90-10 / 80-20, Beron mouse (n = 6) at 90-10 / 80-20 / 70-30 on a shared condition axis; thin lines = individual animals, bold = mean +/- SEM. Legend 'Marmoset (n = 5)' / 'Beron mouse (n = 6)'. Dotted line in the alpha panel marks the upper fit bound.

Data: `cross_species_comparison/outputs/marmoset_thresholds/marmoset_sticky_model_params_by_animal_by_condition.csv`; `cross_species_comparison/outputs/marmoset_thresholds/sticky_model_params_by_mouse_by_condition.csv`; `analyses/RA6_9010_vs_8020/rl_fits_marmoset_9010_8020.csv and rl_fits_mouse_9010_8020.csv (cross-check)`

Key numbers:
- Marmoset alpha mean (cohort of 5): 100-0 0.997 (SEM 0.003; 4/5 at the 0.9999 bound, Zazu 0.984), 90-10 0.873 (SEM 0.054; values 0.737, 0.824, 0.999, 1.000, 0.805), 80-20 0.782 (SEM 0.047) [marmoset_sticky_model_params_by_animal_by_condition.csv]
- Beron mouse alpha mean: 90-10 0.648 (0.028), 80-20 0.529 (0.035), 70-30 0.517 (0.039) [sticky_model_params_by_mouse_by_condition.csv]
- Marmoset beta mean: 1.11 / 1.14 / 1.08; Beron mouse beta: 2.05 / 2.70 / 2.08
- Marmoset kappa mean: 1.38 / 1.38 / 1.29; Beron mouse kappa: 1.56 / 1.82 / 2.29
- Max |difference| vs RA6 rl_fits_*_9010_8020.csv for the same animal x condition: 6.6e-6
- All means/SEMs above are copied from computed_numbers_comparison.json (S2_07.stats), which the build script writes from the CSVs

Caveats:
- Sunflower's alpha sits at the 0.9999 upper bound at 90-10 (RA6 rl_fits flags at_bound = alpha); at 100-0 four of the five cohort marmosets (Fiona, Knuckles, Sonic, Sunflower) are at the bound, so 100-0 alpha is a censored value and its SEM (0.003) is not meaningful.
- The source marmoset CSV also contains Raven and Tuna (out-of-cohort, 100-0 and/or 90-10 only); they are excluded here to match RA6's 5-animal cohort, so the means differ from marmoset_sticky_model_params_summary_by_condition.csv (which averages 7 animals at 100-0).
- m6 has only 6 sessions / 4,999 trials at 70-30 (RA6 session_trial_counts_mouse.csv); its 70-30 beta (0.57) is the low outlier in the beta panel.
- Marmoset 100-0 is uncued VDT-reversal data; the model is fitted identically but the deterministic schedule drives alpha to the bound.
- Y-axes use different ranges per parameter; no statistics are printed on the figure (RA6 manifest: 90-10->80-20 alpha change p_wilcoxon 0.125 marmoset, 0.031 mouse; beta 0.625 / 0.031; kappa 0.44 / 0.0625).
- QA fix (2026-10-02): the earlier manifest text reported marmoset alpha '100-0 1.000' and '90-10 SEM 0.049'; re-derived from the CSV they are 0.997 and 0.054 (the figure itself was already correct).

### S2_08 — Performance by reward probability
`section2_mouse/figures/S2_08_performance_by_condition.svg`  (11.92 x 5.64)

Accuracy (P(chose the high-probability side)) and reward rate per animal per condition: marmoset (n = 5) at 100-0 / 90-10 / 80-20, Beron mouse (n = 6) at 90-10 / 80-20 / 70-30, WCL mouse (n = 7, dashed) at 90-10 / 80-20. Thin lines = individual animals, bold = mean +/- SEM; shared y-axis across panels, y-label on the left panel only (panel titles 'Accuracy' / 'Reward rate' name the measures). The 90-10 -> 80-20 accuracy drop is annotated for marmoset and Beron mouse.

Data: `analyses/RA6_9010_vs_8020/performance_marmoset.csv`; `analyses/RA6_9010_vs_8020/performance_mouse.csv`; `cross_species_comparison/matched_volatility_cohort1/performance_wcl.csv`; `analyses/RA6_9010_vs_8020/manifest.json performance_test_* (cross-check)`

Key numbers:
- Marmoset accuracy mean: 100-0 0.790, 90-10 0.738, 80-20 0.686; 90-10->80-20 delta -0.052 (matches manifest -0.0521) [performance_marmoset.csv]
- Beron mouse accuracy mean: 90-10 0.856, 80-20 0.828, 70-30 0.731; 90-10->80-20 delta -0.028 (matches manifest -0.0275) [performance_mouse.csv]
- WCL mouse accuracy mean: 90-10 0.792, 80-20 0.738; delta -0.054 [performance_wcl.csv]
- Reward rate means: marmoset 0.790 / 0.684 / 0.602; Beron 0.781 / 0.696 / 0.593; WCL 0.734 / 0.641
- Reward-rate 90-10->80-20 drop: marmoset -0.083, Beron mouse -0.085 (RA6 manifest performance_test_*)

Caveats:
- WCL 100-0 rows are excluded: they are shaping sessions (1-14 sessions per mouse, 3 of 4 flagged unstable in session_trial_counts_wcl.csv, one with a known block-length anomaly).
- Marmoset 100-0 reward rate equals accuracy by construction (deterministic reward).
- Session inclusion follows RA6 (min 5 sessions per condition; out-of-cohort marmosets Coral/Raven/Tuna excluded).
- WCL cohort caveats as in S2_06 (DCZ/saline pooled, inferred virus groups).
- QA fix (2026-10-02): removed the right panel's rotated 'Reward rate' y-label, which duplicated the panel title and floated next to a tick-label-free spine (sharey).

Builder notes:
- manifest_comparison.json: QA pass 2026-10-02 on Section 2b (build_section2_comparison.py edited in place, all five figures rebuilt with `python3 build_section2_comparison.py`; every S2_05/S2_05b arm mean again prints OK against RA6 manifest.json to <1e-9). Fixed: (major) S2_06 'below unity' label moved off the unity diagonal to the empty lower-right quadrant; (minor) S2_05 duplicate marmoset legend (fig.add_artist removed; each legend string now appears once in the SVG); (minor) S2_08 redundant right-panel y-label removed; (minor) manifest key_numbers for S2_07 (marmoset alpha 100-0 0.997, 90-10 SEM 0.054) and S2_06 (marmoset dDirected +0.115, WCL +0.007) re-derived from the CSVs via computed_numbers_comparison.json, no tuning; (minor) cohort naming unified to 'Beron mouse (n = 6)' in the S2_05, S2_05b and S2_07 legends and the S2_05/S2_05b group labels, matching S2_06/S2_08; (minor, polish) S2_06 WCL CI bars and 70-30 arrows lightened so the Beron squares stay legible, CI values unchanged. Not changed: per-animal dot colors in S2_05/S2_05b stay on the manuscript animal palette for consistency with S2_04's per-animal lines; recorded as a caveat (caption should say dots are animals). All SVGs: Arial, text as text (assert_text_is_text passed), font sizes 18/22/24 pt only, no panel letters, PNG previews re-inspected after the rebuild.
- manifest_core.json: Section 2 core figures (S2_01-S2_04). SVGs have text as text (svg.fonttype=none), Arial, poster-native sizes; PNG previews alongside. S2_03 recomputes the K-means/PCA validation through the pipeline's own functions and caches the result in cache/S2_03_kmeans_pca_result.pkl (--recompute to redo). Beron data and all CSV inputs are local; no network volume needed.

## Section 3 — States across the mouse lifespan

Scripts: `build_section3_artifact_control.py`, `build_section3_block_position.py`, `build_section3_crosscohort_prediction.py`, `build_section3_deconfound.py`, `build_section3_fingerprint_biology.py`, `build_section3_identification.py`, `build_section3_individual.py`, `build_section3_individual_deep.py`, `build_section3_lapse_model.py`, `build_section3_plasticity.py`, `build_section3_policy_deep.py`, `build_section3_predict_decline.py`, `build_section3_reward_cost.py`, `build_section3_satiety.py`, `build_section3_session_inference.py`, `build_section3_sex_within_schedule.py`

### S3_01 — Age coverage of the longitudinal and cross-sectional mice
`section3_lifespan/figures/S3_01_age_coverage.svg`  (10 x 8)

Bottom: one row per longitudinal mouse (n = 151; males above, females below, each sorted by first age), one tick per 80-20 session at the mouse's age (weeks) in that session; grey bars alternate shading across retraining blocks (retrain 0-6). Top: stacked histogram of first-exposure age for the 151-mouse cross-sectional set (5-week bins).

Data: `/Users/kevinmastro/Documents/Github/thyroid_aging_behavior/data/interim/bandit_trials_subset.parquet`; `/Users/kevinmastro/Documents/Github/thyroid_aging_behavior/data/processed/animal_table.csv`

Key numbers:
- longitudinal mice: 113 M, 38 F; sessions plotted: 7476 (trials cache)
- session ages span 5.4-136.3 wk; first-exposure age 5.4-100.7 wk (trials cache)
- cross-sectional set: 151 mice (113 M, 38 F), first-exposure age 5.4-100.7 wk, median 15.4 (per_animal_measures.csv)

### S3_02 — Same mouse, young and old: a session colored by state
`section3_lifespan/figures/S3_02_young_old_sessions.svg`  (12 x 8)

Two 80-20 sessions from KM male CR (the KM male with the widest age span, 77 wk): top CR_112923 at 30.1 wk (retrain 1, 358 trials), bottom CR_030625 at 96.3 wk (retrain 6, 440 trials). Rows: block high-reward side, choices (filled = rewarded), 5-trial rolling accuracy, trial-by-trial state (marmoset thresholds). Both sessions share the trial axis.

Data: `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`

Key numbers:
- young session occupancy (5-state denominator): {'Exploitation': 0.5, 'Directed Exploration': 0.093, 'Random Exploration': 0.008, 'Left Bias': 0.14, 'Right Bias': 0.258} (trials cache)
- old session occupancy: {'Exploitation': 0.555, 'Directed Exploration': 0.053, 'Random Exploration': 0.009, 'Left Bias': 0.075, 'Right Bias': 0.308} (trials cache)
- young: 20 blocks, accuracy 0.69; old: 24 blocks, accuracy 0.66

Caveats:
- Session choice rule: the KM male with the widest session-age span; young = earliest retrain>=1 session with 300-500 trials; old = last session of the last retrain block with 300-500 trials. All KM males have ~77 wk spans (same calendar), so the tie was broken by max span then alphabetical order.
- Layout follows Final_Paper_Pipeline/src/plotting/fig7.plot_panel_a (block strip, rolling accuracy, state strip) with a choices/rewards row added; the Section 1 builder's S1_03 may differ in detail.

### S3_03 — State occupancy vs age (marmoset thresholds)
`section3_lifespan/figures/S3_03_occupancy_vs_age.svg`  (12 x 7.5)

Six panels (5 states + Left+Right Bias): occupancy (%, denominator = trials in the 5 named states) per (mouse, retrain block) vs mean age of the block. Thin lines connect each mouse's blocks (colored by sex); heavy points = mean +/- SEM per sex within age bins ['<30', '30–50', '50–70', '70–90', '90–110', '≥110'] wk (x = mean block age in bin, males/females offset by +/-1 wk). Classifier: run_pipeline add_rolling_features + classify_state_updated_noAdapting with THRESHOLD_SETS['marmoset']. n = 565 blocks, 147 mice.

Data: `section3_lifespan/cache/block_summary_marmoset.csv`; `/Users/kevinmastro/Documents/Github/thyroid_aging_behavior/data/interim/bandit_trials_subset.parquet`; `/Users/kevinmastro/Documents/Github/thyroid_aging_behavior/data/processed/animal_table.csv`

Key numbers:
- blocks plotted: 565 ({'F': 204, 'M': 361} by sex); excluded <5 sessions: 11 (block_summary_marmoset.csv)
- age bins (wk) ['<30', '30–50', '50–70', '70–90', '90–110', '≥110']; blocks per bin M=[99, 68, 73, 60, 45, 16], F=[51, 41, 53, 32, 21, 6]
- thresholds marmoset: {'bias_dev_floor': 0.4, 'bias_pright_lo': 0.4, 'bias_pright_hi': 0.6, 'random_acc_ceiling': 0.4, 'directed_acc_ceiling': 0.6, 'directed_switch_floor': 0.2}
- Spearman occupancy vs age, Exploitation: males rho=-0.068 p=0.195 (n=361); females rho=+0.280 p=0.0001 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Directed Exploration: males rho=-0.261 p=0 (n=361); females rho=-0.408 p=0 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Random Exploration: males rho=+0.213 p=0 (n=361); females rho=+0.056 p=0.424 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Left Bias: males rho=+0.025 p=0.638 (n=361); females rho=+0.037 p=0.598 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Right Bias: males rho=+0.011 p=0.832 (n=361); females rho=-0.010 p=0.882 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Bias_Total: males rho=+0.196 p=0.0002 (n=361); females rho=+0.088 p=0.211 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- mean occupancy (%) across blocks by sex: {'F': {'Exploitation': 48.0, 'Directed Exploration': 8.8, 'Random Exploration': 1.3, 'Left Bias': 23.6, 'Right Bias': 18.2, 'Bias_Total': 41.8}, 'M': {'Exploitation': 49.9, 'Directed Exploration': 8.7, 'Random Exploration': 1.2, 'Left Bias': 22.5, 'Right Bias': 17.7, 'Bias_Total': 40.2}}

Caveats:
- This is the 37-animal local subset (bandit_trials_subset.parquet) of the 95-mouse longitudinal cohort; the full ALL_merged_df.csv on /Volumes/Neurobio was offline, so the script takes --data to re-run on it.
- The bandit repo's own 4-state analysis (mastro_mouse_bandit_analysis NB07, 192 mouse x retrain rows) found no occupancy trend with age: Pearson r = -0.007 for Exploitation and r = 0.031 for Exploration (verified in the notebook output).
- Spearman values are descriptive and uncorrected; blocks from the same mouse are not independent and age is confounded with task exposure (retrain number) and with cohort/sex (KM cohort = males only).
- Occupancy denominator excludes 'Unknown' trials (first two trials of each session, rolling min_periods = 3), following RA6_9010_vs_8020/lib.occupancy_by_id_condition rather than run_pipeline main's all-trials normalization.
- ? kept sessions have < 30 trials and ? have median ITI > 3 s (thyroid-repo 'qualifying' rules); they were kept here because the spec pipeline only excludes 100-0 and mirrored sessions (per-block counts are in block_summary_*.csv).
- Same classifier, very different mice: pooled all-trial fractions here (Exploitation nan, Left+Right Bias 0.00) vs Beron 80-20 in Section 2 (Exploitation 0.76, Bias 0.18; state_proportions_by_condition.csv); Beron 80-20 accuracy 0.83 vs nan here. With Expected_PRight = 1/0 and a deviation floor of 0.4, any 5-trial window with <= 2 high-side choices is labelled Bias, so lower accuracy maps directly onto Bias occupancy.

### S3_03b — State occupancy vs age (mouse-calibrated thresholds)
`section3_lifespan/figures/S3_03b_occupancy_vs_age_mouse_calibrated.svg`  (12 x 7.5)

Six panels (5 states + Left+Right Bias): occupancy (%, denominator = trials in the 5 named states) per (mouse, retrain block) vs mean age of the block. Thin lines connect each mouse's blocks (colored by sex); heavy points = mean +/- SEM per sex within age bins ['<30', '30–50', '50–70', '70–90', '90–110', '≥110'] wk (x = mean block age in bin, males/females offset by +/-1 wk). Classifier: run_pipeline add_rolling_features + classify_state_updated_noAdapting with THRESHOLD_SETS['mouse_calibrated']. n = 565 blocks, 147 mice.

Data: `section3_lifespan/cache/block_summary_mouse_calibrated.csv`; `/Users/kevinmastro/Documents/Github/thyroid_aging_behavior/data/interim/bandit_trials_subset.parquet`; `/Users/kevinmastro/Documents/Github/thyroid_aging_behavior/data/processed/animal_table.csv`

Key numbers:
- blocks plotted: 565 ({'F': 204, 'M': 361} by sex); excluded <5 sessions: 11 (block_summary_mouse_calibrated.csv)
- age bins (wk) ['<30', '30–50', '50–70', '70–90', '90–110', '≥110']; blocks per bin M=[99, 68, 73, 60, 45, 16], F=[51, 41, 53, 32, 21, 6]
- thresholds mouse_calibrated: {'bias_dev_floor': 0.63, 'bias_pright_lo': 0.4, 'bias_pright_hi': 0.6, 'random_acc_ceiling': 0.55, 'directed_acc_ceiling': 0.82, 'directed_switch_floor': 0.16}
- Spearman occupancy vs age, Exploitation: males rho=+0.181 p=0.0006 (n=361); females rho=+0.502 p=0 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Directed Exploration: males rho=-0.289 p=0 (n=361); females rho=-0.423 p=0 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Random Exploration: males rho=-0.147 p=0.005 (n=361); females rho=-0.431 p=0 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Left Bias: males rho=+0.036 p=0.501 (n=361); females rho=+0.092 p=0.193 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Right Bias: males rho=+0.027 p=0.61 (n=361); females rho=+0.052 p=0.458 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- Spearman occupancy vs age, Bias_Total: males rho=+0.221 p=0 (n=361); females rho=+0.255 p=0.0002 (n=204) -- descriptive, uncorrected, blocks within a mouse not independent
- mean occupancy (%) across blocks by sex: {'F': {'Exploitation': 38.2, 'Directed Exploration': 18.5, 'Random Exploration': 10.1, 'Left Bias': 19.7, 'Right Bias': 13.5, 'Bias_Total': 33.2}, 'M': {'Exploitation': 40.0, 'Directed Exploration': 18.6, 'Random Exploration': 9.6, 'Left Bias': 18.6, 'Right Bias': 13.2, 'Bias_Total': 31.7}}

Caveats:
- This is the 37-animal local subset (bandit_trials_subset.parquet) of the 95-mouse longitudinal cohort; the full ALL_merged_df.csv on /Volumes/Neurobio was offline, so the script takes --data to re-run on it.
- The bandit repo's own 4-state analysis (mastro_mouse_bandit_analysis NB07, 192 mouse x retrain rows) found no occupancy trend with age: Pearson r = -0.007 for Exploitation and r = 0.031 for Exploration (verified in the notebook output).
- Spearman values are descriptive and uncorrected; blocks from the same mouse are not independent and age is confounded with task exposure (retrain number) and with cohort/sex (KM cohort = males only).
- Occupancy denominator excludes 'Unknown' trials (first two trials of each session, rolling min_periods = 3), following RA6_9010_vs_8020/lib.occupancy_by_id_condition rather than run_pipeline main's all-trials normalization.
- ? kept sessions have < 30 trials and ? have median ITI > 3 s (thyroid-repo 'qualifying' rules); they were kept here because the spec pipeline only excludes 100-0 and mirrored sessions (per-block counts are in block_summary_*.csv).
- Same classifier, very different mice: pooled all-trial fractions here (Exploitation nan, Left+Right Bias 0.00) vs Beron 80-20 in Section 2 (Exploitation 0.69, Bias 0.14; state_proportions_by_condition.csv); Beron 80-20 accuracy 0.83 vs nan here. With Expected_PRight = 1/0 and a deviation floor of 0.63, any 5-trial window with <= 2 high-side choices is labelled Bias, so lower accuracy maps directly onto Bias occupancy.

### S3_04 — First-exposure state occupancy by age at first exposure
`section3_lifespan/figures/S3_04_first_exposure_by_age_group.svg`  (12 x 7.5)

Retrain-0 (first 80-20 exposure) occupancy per mouse, grouped by age at the first 80-20 session (tick label = group median; group ranges ['5.4-12.0', '14.0-17.0', '18.1-22.3', '28.3-32.6', '59.1-99.0'] wk; edges [0, 12, 18, 25, 40, 100]), points colored by sex, horizontal bars = mean +/- SEM per sex where a group has >= 3 mice of that sex. n = 146 mice ({'F': 38, 'M': 108}). Marmoset thresholds.

Data: `section3_lifespan/cache/block_summary_marmoset.csv`

Key numbers:
- mice per group: {'9': 51, '15': 34, '20': 22, '29': 23, '70': 16}; by sex: {Interval(0, 12, closed='right'): {'F': 15, 'M': 36}, Interval(12, 18, closed='right'): {'F': 15, 'M': 19}, Interval(18, 25, closed='right'): {'F': 0, 'M': 22}, Interval(25, 40, closed='right'): {'F': 8, 'M': 15}, Interval(40, 100, closed='right'): {'F': 0, 'M': 16}}
- mean occupancy (%) by group x sex: [{'grp': '(0, 12]', 'sex': 'F', 'Exploitation': 48.8, 'Directed Exploration': 11.4, 'Random Exploration': 1.0, 'Left Bias': 21.8, 'Right Bias': 16.9, 'Bias_Total': 38.8}, {'grp': '(0, 12]', 'sex': 'M', 'Exploitation': 50.1, 'Directed Exploration': 10.3, 'Random Exploration': 1.1, 'Left Bias': 22.0, 'Right Bias': 16.6, 'Bias_Total': 38.6}, {'grp': '(12, 18]', 'sex': 'F', 'Exploitation': 47.1, 'Directed Exploration': 12.0, 'Random Exploration': 1.1, 'Left Bias': 20.6, 'Right Bias': 19.2, 'Bias_Total': 39.8}, {'grp': '(12, 18]', 'sex': 'M', 'Exploitation': 49.5, 'Directed Exploration': 10.6, 'Random Exploration': 1.1, 'Left Bias': 21.7, 'Right Bias': 17.2, 'Bias_Total': 38.8}, {'grp': '(18, 25]', 'sex': 'M', 'Exploitation': 50.8, 'Directed Exploration': 10.0, 'Random Exploration': 1.1, 'Left Bias': 22.6, 'Right Bias': 15.5, 'Bias_Total': 38.1}, {'grp': '(25, 40]', 'sex': 'F', 'Exploitation': 45.6, 'Directed Exploration': 12.5, 'Random Exploration': 1.3, 'Left Bias': 22.6, 'Right Bias': 18.0, 'Bias_Total': 40.6}, {'grp': '(25, 40]', 'sex': 'M', 'Exploitation': 49.0, 'Directed Exploration': 10.6, 'Random Exploration': 1.2, 'Left Bias': 22.4, 'Right Bias': 16.8, 'Bias_Total': 39.3}, {'grp': '(40, 100]', 'sex': 'M', 'Exploitation': 48.7, 'Directed Exploration': 9.1, 'Random Exploration': 1.4, 'Left Bias': 22.0, 'Right Bias': 18.8, 'Bias_Total': 40.8}]

Caveats:
- Age groups are the natural clusters of first-exposure age in this subset (cohorts started the task together), so group = cohort/sex to a large extent: the 20 wk and 59-60 wk groups are KM males only.
- Retrain-0 blocks include the first 80-20 sessions after 100-0 shaping, i.e. task acquisition, not steady-state behavior.

### S3_05 — Within-state response timing vs age
`section3_lifespan/figures/S3_05_within_state_iti_vs_age.svg`  (11.6 x 5.4)

Mean inter-trial interval (0_ITI, s) of trials classified as Exploitation (left) and as Directed + Random Exploration (right), per (mouse, retrain block) vs mean age of the block; shared y. Thin lines = one mouse across its blocks (sex colors); heavy points = mean +/- SEM per sex within age bins ['<30', '30–50', '50–70', '70–90', '90–110', '≥110'] wk (x = mean block age in bin, sexes offset +/-1 wk). Rule: ITIs > 60 s dropped and sessions with median ITI > 3 s dropped before averaging. n = 565 blocks, 147 mice.

Data: `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`; `section3_lifespan/cache/block_summary_marmoset.csv`

Key numbers:
- blocks plotted: 565 ({'F': 204, 'M': 361} by sex), 147 mice (block_summary_marmoset.csv)
- exclusions (trial cache): 2075 ITIs > 60 s (0.07 % of trials) and 37 of 7476 sessions with median ITI > 3 s; 3112318 trials kept before the state split
- Spearman mean ITI in Exploitation vs age: males rho=-0.330 p=1.32e-10 (n=361 blocks); females rho=-0.518 p=2.13e-15 (n=204 blocks) -- descriptive, uncorrected
- Spearman mean ITI in Exploration (Directed + Random) vs age: males rho=-0.179 p=0.000618 (n=361 blocks); females rho=-0.464 p=2.81e-12 (n=204 blocks) -- descriptive, uncorrected
- mean within-state ITI (s) across blocks by sex: {'F': {'iti_Exploitation': 2.062, 'iti_Exploration': 2.596}, 'M': {'iti_Exploitation': 2.085, 'iti_Exploration': 2.473}}
- exploration / exploitation ITI ratio per block: median 1.20 (IQR 1.08-1.33); blocks with ratio > 1: 501 of 565
- iti_Exploitation plotted (with exclusions) minus cache iti_mean_Exploitation (no exclusions): median -0.000 s, range -0.564 to +0.001 s; Spearman between the two = 0.989 (block_summary_marmoset.csv)
- iti_Exploration plotted (with exclusions) minus cache iti_mean_Exploration (no exclusions): median +0.000 s, range -1.836 to +0.000 s; Spearman between the two = 0.962 (block_summary_marmoset.csv)

Caveats:
- The session-level rule (median ITI > 3 s) is the bandit repo's flag_anomalous_timing_sessions (mastro_mouse_bandit_analysis data.py, DEFAULT_MAX_SESSION_MEDIAN_ITI = 3.0); that repo deliberately does NOT drop single long ITIs, so the 60-s trial cap here follows the poster spec, not the bandit repo (it removes 0.07 % of trials).
- 0_ITI is the ITI column attached to each trial row ('{n}_ITI for n in 0-3: current trial (0) and lagged trials', bandit-repo README column notes, which are marked 'inferred'); whether it is measured before or after that trial's response was not verified here. ITI is not a classifier input. Means (not medians) are shown so the right-skewed ITI tail still counts; the cache's iti_mean_* columns (no exclusions) differ slightly (see key_numbers).
- Direction agrees with the bandit repo's own analyses: NB10 (males, session-median ITI averaged per block, MIN_SESSIONS = 10) shows a smooth decline from ~1.8 s at ~18 wk to ~1.4 s at ~130 wk, and NB09 found age keeps its correlation with ITI after partialling out exposure index (Spearman -0.53 raw -> -0.47 partial) while exposure does not. Values here are higher because they are per-trial means (right-skewed), not session medians.
- The bandit repo's own within-state analysis (mastro_mouse_bandit_analysis NB08 Part A2 / NB14) reports exploration trials ~1.7x slower than exploitation trials in males; the ratio here is computed on the pooled-sex block set.
- Spearman values are descriptive and uncorrected; retrain blocks from the same mouse are not independent and age is confounded with task exposure (retrain number) and with cohort/sex (KM cohort = males only).
- 37-animal local subset (bandit_trials_subset.parquet) of the 95-mouse longitudinal cohort; the full ALL_merged_df.csv on /Volumes/Neurobio was offline (the Part 3a builder takes --data to rebuild the caches on it).
- Age bins and the block set (254 (mouse, retrain) blocks with >= 5 sessions; marmoset thresholds) are those of S3_03.

### S3_06 — Side bias vs age
`section3_lifespan/figures/S3_06_side_bias_vs_age.svg`  (11.8 x 5.4)

Left: Left + Right Bias occupancy (%, denominator = trials in the 5 named states) per (mouse, retrain block) vs mean block age. Right: mean |choice deviation| per block, where choice deviation = |5-trial rolling P(right) - P(right) of the high-reward side (1 or 0)| (run_pipeline.add_rolling_features; the classifier's bias input, > 0.4 -> Bias). Thin lines = one mouse across blocks (sex colors); heavy points = mean +/- SEM per sex within age bins ['<30', '30–50', '50–70', '70–90', '90–110', '≥110'] wk (sexes offset +/-1 wk). n = 565 blocks, 147 mice.

Data: `section3_lifespan/cache/block_summary_marmoset.csv`

Key numbers:
- blocks plotted: 565 ({'F': 204, 'M': 361} by sex), 147 mice (block_summary_marmoset.csv)
- Spearman Left+Right Bias occupancy vs age: males rho=+0.196 p=0.000185 (n=361 blocks); females rho=+0.088 p=0.211 (n=204 blocks) -- descriptive, uncorrected
- Spearman mean |choice deviation| vs age: males rho=+0.162 p=0.00204 (n=361 blocks); females rho=+0.041 p=0.562 (n=204 blocks) -- descriptive, uncorrected
- means across blocks by sex: Bias occupancy (%) {'F': 41.8, 'M': 40.2}, |choice deviation| {'F': 0.422, 'M': 0.407}
- Spearman between the two measures across blocks: rho=+0.990 (they share the rolling P(right) input)

Caveats:
- Both measures are derived from the same rolling P(right); |choice deviation| is also lowered by high accuracy, so it reads as 'distance from always choosing the high side', not pure side preference.
- Bias occupancy is high overall (~40 %) because with Expected_PRight = 1/0 any 5-trial window with <= 2 high-side choices is Bias (see S3_03 caveats); Spearman vs age for Bias_Total matches S3_03's value by construction.
- Spearman values are descriptive and uncorrected; retrain blocks from the same mouse are not independent and age is confounded with task exposure (retrain number) and with cohort/sex (KM cohort = males only).
- 37-animal local subset (bandit_trials_subset.parquet) of the 95-mouse longitudinal cohort; the full ALL_merged_df.csv on /Volumes/Neurobio was offline (the Part 3a builder takes --data to rebuild the caches on it).
- Age bins and the block set (254 (mouse, retrain) blocks with >= 5 sessions; marmoset thresholds) are those of S3_03.

### S3_07 — Choice rigidity vs age
`section3_lifespan/figures/S3_07_choice_rigidity_vs_age.svg`  (11.8 x 5.1)

Left: win-stay probability per (mouse, retrain block) vs mean block age; middle: lose-switch probability. Right: choice-kernel weight κ of the manuscript's sticky Q-learning model (α, β, κ; run_pipeline.fit_sticky_model, L-BFGS-B) fit to each block's 80-20 trials in chronological order with 3 random restarts. Thin lines = one mouse across blocks (sex colors); heavy points = mean +/- SEM per sex within age bins ['<30', '30–50', '50–70', '70–90', '90–110', '≥110'] wk (sexes offset +/-1 wk). n = 565 blocks, 147 mice.

Data: `section3_lifespan/cache/block_summary_marmoset.csv`; `section3_lifespan/cache/sticky_fits_by_block.csv`; `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`

Key numbers:
- blocks plotted: 565 ({'F': 204, 'M': 361} by sex), 147 mice (block_summary_marmoset.csv)
- Spearman win-stay vs age: males rho=+0.088 p=0.0937 (n=361 blocks); females rho=+0.465 p=2.49e-12 (n=204 blocks) -- descriptive, uncorrected
- Spearman lose-switch vs age: males rho=-0.295 p=1.15e-08 (n=361 blocks); females rho=-0.429 p=1.48e-10 (n=204 blocks) -- descriptive, uncorrected
- means across blocks by sex: {'F': {'win_stay': 0.938, 'lose_switch': 0.21}, 'M': {'win_stay': 0.95, 'lose_switch': 0.221}}
- Spearman sticky-Q kappa vs age: males rho=+0.299 p=6.83e-09 (n=361 blocks); females rho=+0.476 p=6.14e-13 (n=204 blocks) -- descriptive, uncorrected
- sticky-Q parameters across blocks by sex (mean, SEM): {'F': {('alpha', 'mean'): 0.665, ('alpha', 'sem'): 0.021, ('beta', 'mean'): 3.614, ('beta', 'sem'): 0.781, ('kappa', 'mean'): 1.847, ('kappa', 'sem'): 0.035}, 'M': {('alpha', 'mean'): 0.736, ('alpha', 'sem'): 0.014, ('beta', 'mean'): 3.403, ('beta', 'sem'): 0.547, ('kappa', 'mean'): 1.834, ('kappa', 'sem'): 0.027}}
- kappa fits: 576 blocks in 4.8 min (3 restarts, 8 workers); at a parameter bound: 134 ({'none': 442, 'alpha': 72, 'alpha,beta': 62}); not converged: 1 (sticky_fits_by_block.csv)
- Spearman kappa vs win-stay across blocks rho=+0.573; kappa vs lose-switch rho=-0.976
- kappa in at-bound fits: mean 2.26 (n=131) vs 1.71 in interior fits; Spearman kappa vs age per sex excluding at-bound fits: Female rho=+0.512 (n=158); Male rho=+0.270 (n=276)

Caveats:
- Win-stay = P(repeat previous choice | previous trial rewarded), lose-switch = P(switch | previous unrewarded), previous trial within the same session (compute_win_stay_lose_switch logic), all 80-20 trials of the block, not split by state.
- kappa fits use 3 restarts (the pipeline's run_pipeline/RA6 fits use 10) as the task specified; trials are concatenated chronologically within a block (run_pipeline main sorts by the Session string) and Q is carried across session boundaries as in the pipeline. A 10-restart sensitivity run is compared in key_numbers when present.
- 134 of 576 fits have a parameter within 1e-3 of a bound (flagged in at_bound, RA6 lib._flag_bounds rule: alpha -> 0 or 1 and/or beta -> 50, i.e. the Q term is degenerate and the choice kernel carries the fit); they are plotted unchanged and key_numbers give kappa vs age with them excluded.
- kappa is close to a re-description of lose-switch across these blocks (Spearman in key_numbers), so the two right panels are not independent evidence.
- The bandit repo's own sticky fit (mastro_mouse_bandit_analysis NB10, males, its own fit-quality filter, MIN_SESSIONS = 10) also reports kappa rising with age (~1.5-1.6 at 40-70 wk to ~1.7-1.9 by 100-135 wk) and lose-switch declining after ~110 wk; NB03 attributes the retrain 0 -> 1 kappa jump to training history, not aging.
- Spearman values are descriptive and uncorrected; retrain blocks from the same mouse are not independent and age is confounded with task exposure (retrain number) and with cohort/sex (KM cohort = males only).
- 37-animal local subset (bandit_trials_subset.parquet) of the 95-mouse longitudinal cohort; the full ALL_merged_df.csv on /Volumes/Neurobio was offline (the Part 3a builder takes --data to rebuild the caches on it).
- Age bins and the block set (254 (mouse, retrain) blocks with >= 5 sessions; marmoset thresholds) are those of S3_03.

### S3_08 — First exposure across the lifespan
`section3_lifespan/figures/S3_08_first_exposure_lifespan.svg`  (10.8 x 7.9)

Cross-sectional first 80-20 exposure for 142 mice: P(choose high side), P(switch) after two consecutive unrewarded same-side choices (p_switch_aa), median trial duration (s) and median ITI (s) per mouse vs age at first exposure (weeks, log x). One dot per mouse colored by sex; lines = LOWESS per sex (frac 0.67, in log-age).

Data: `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`; `/Users/kevinmastro/Documents/Github/thyroid_aging_behavior/results/05_hochbaum_t3_comparison/age_trends.csv`

Key numbers:
- mice: 142 ({'F': 38, 'M': 104} by sex); age range males 6.9-100.9 wk, females 7.3-30.8 wk (computed from trials_classified_marmoset_thresholds.parquet (retrain-0 block, 80-20 sessions 6-10 or all if < 6; >= 3 sessions))
- P(switch) column: p_switch_aa present (P(switch | two consecutive unrewarded same-side choices), Hochbaum's T3-sensitive history; histories with <= 50 occurrences are NaN); missing p_switch_aa: 0
- Spearman P(high) vs age: males rho=-0.111 p=0.262 (n=104 mice); females rho=-0.157 p=0.346 (n=38 mice) -- descriptive, uncorrected
- Spearman P(switch | aa) vs age: males rho=-0.009 p=0.924 (n=104 mice); females rho=-0.071 p=0.673 (n=38 mice) -- descriptive, uncorrected
- Spearman median trial duration vs age: males rho=+0.469 p=5.24e-07 (n=104 mice); females rho=+0.049 p=0.771 (n=38 mice) -- descriptive, uncorrected
- Spearman median ITI vs age: males rho=+0.036 p=0.72 (n=104 mice); females rho=-0.095 p=0.572 (n=38 mice) -- descriptive, uncorrected
- medians by sex: {'F': {'p_high': 0.639, 'p_switch_aa': 0.319, 'trialDuration_median': 0.328, 'iti_median': 1.57}, 'M': {'p_high': 0.652, 'p_switch_aa': 0.289, 'trialDuration_median': 0.335, 'iti_median': 1.708}}
- mice per Age_group: {'<12': 41, '12-18': 39, '18-25': 24, '25-40': 22, '>40': 16}; per sex: {'F': {'12-18': 14, '18-25': 1, '25-40': 8, '<12': 15, '>40': 0}, 'M': {'12-18': 25, '18-25': 23, '25-40': 14, '<12': 26, '>40': 16}}
- thyroid-repo NB05 age_trends.csv (Spearman; Holm within the male primary family p_high/tau/p_switch_aa/beta, FDR-BH for every other endpoint x sex): significant only male trialDuration_median rho=+0.50 p_adj=2.8e-05; female p_switch_AA rho=+0.43 p_adj=0.04 (flips under leave-one-animal-out); female p_switch_aA rho=+0.43 p_adj=0.04 (flips under leave-one-animal-out)

Caveats:
- Females only cover 3-27 wk of first-exposure age (males 3-95 wk), so sex comparisons at older ages are not possible and the female LOWESS is confined to that range.
- x is log-scaled to spread the many young animals (cohorts cluster at 9-15 wk); LOWESS (frac 0.67) is fit in log-age.
- Cross-sectional: each mouse contributes its first 80-20 exposure only (acquisition, not steady state); measures are the thyroid-repo notebook 05 Hochbaum-style per-animal measures (hochbaum.animal_measures on the late first-exposure sessions), not the state classifier. Trial duration and ITI are per-session medians averaged per mouse (bandit-repo build_session_features) after dropping sessions with median ITI > 3 s; no single-ITI cap is applied there.
- The male LOWESS for P(high) and P(switch) after two losses is inverted-U (highest at ~10-30 wk, lower at 2-5 wk and 60+ wk), which a monotone Spearman test does not capture; the 60+ wk group has 9 males.
- Notebook 05 of the thyroid repo found no male age trend surviving multiple-comparison correction except trial duration (rho 0.50, FDR-BH p_adj 2.8e-05; the Holm-corrected primary family p_high/tau/p_switch_aa/beta was all n.s.). In females p_switch_AA and p_switch_aA reached FDR p_adj 0.04 but flip under leave-one-animal-out, so NB05 treats them as fragile. The Spearman values here are the same descriptive statistics, uncorrected.

### S3_09 — Candidate screen: which measures track an individual
`section3_lifespan/figures/S3_09_measure_screen.svg`  (see svg)

Lollipops for every candidate measure: split-half reliability of each mouse's age slope (left) and ICC between mice (right); filled = significant / selected; colour = measure family.

Data: `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`; `section3_lifespan/cache/sticky_fits_by_block.csv`

Key numbers:
- accuracy: ICC 0.59, split-half rho 0.68 (p 8.3e-08), median slope +0.0020/10 wk, 64% positive
- reward rate: ICC 0.50, split-half rho 0.64 (p 1.15e-06), median slope +0.0021/10 wk, 62% positive
- Bias occupancy (L+R): ICC 0.58, split-half rho 0.63 (p 1.95e-06), median slope -0.0009/10 wk, 44% positive
- Exploitation occupancy: ICC 0.42, split-half rho 0.60 (p 7.56e-06), median slope +0.0038/10 wk, 67% positive
- win-stay: ICC 0.41, split-half rho 0.60 (p 8.08e-06), median slope +0.0031/10 wk, 83% positive
- median trial duration (s): ICC 0.55, split-half rho 0.56 (p 2.99e-05), median slope -0.0044/10 wk, 19% positive
- late-block accuracy: ICC 0.56, split-half rho 0.55 (p 4.62e-05), median slope +0.0055/10 wk, 56% positive
- switch rate: ICC 0.57, split-half rho 0.50 (p 0.000299), median slope -0.0034/10 wk, 31% positive
- Left-bias occupancy: ICC 0.66, split-half rho 0.48 (p 0.000542), median slope -0.0020/10 wk, 47% positive
- lose-switch: ICC 0.63, split-half rho 0.47 (p 0.000723), median slope -0.0039/10 wk, 41% positive
- switch after 2 same-side losses: ICC 0.61, split-half rho 0.44 (p 0.00167), median slope -0.0022/10 wk, 42% positive
- Right-bias occupancy: ICC 0.72, split-half rho 0.44 (p 0.00189), median slope +0.0004/10 wk, 52% positive
- mean run length: ICC 0.39, split-half rho 0.43 (p 0.00213), median slope +0.2236/10 wk, 67% positive
- Random-explore occupancy: ICC 0.55, split-half rho 0.43 (p 0.00225), median slope -0.0003/10 wk, 39% positive
- sticky-Q κ: ICC 0.62, split-half rho 0.43 (p 0.00252), median slope +0.0281/10 wk, 64% positive
- state-transition rate: ICC 0.62, split-half rho 0.41 (p 0.00353), median slope -0.0008/10 wk, 44% positive
- LR policy entropy (bits): ICC 0.61, split-half rho 0.41 (p 0.00474), median slope -0.0079/10 wk, 31% positive
- Exploitation bout length: ICC 0.62, split-half rho 0.40 (p 0.00528), median slope +0.0735/10 wk, 62% positive
- Directed-explore occupancy: ICC 0.61, split-half rho 0.39 (p 0.00682), median slope -0.0008/10 wk, 38% positive
- LR side bias |b0|: ICC 0.52, split-half rho 0.38 (p 0.00768), median slope -0.0026/10 wk, 48% positive
- Exploration bout length: ICC 0.34, split-half rho 0.38 (p 0.00743), median slope -0.0194/10 wk, 23% positive

Caveats:
- Unit = one (mouse, retrain) block scored on all its 80-20 sessions (>= 5 sessions); slopes need >= 3 blocks at retrain >= 1, so the trajectory analyses cover the re-exposed subset of mice only.
- Age and task exposure (retrain number) are confounded within animal; a within-animal slope is a slope over age-and-practice. Direction differences BETWEEN animals (the fingerprint) are not explained by shared practice effects.
- Split-half reliability uses odd vs even blocks in age order; permutation null shuffles ages within mouse (200 permutations).
- Selection rule: split-half p < 0.05 and ICC >= 0.3 and permutation p < 0.05; ranked by split-half rho.
- Sticky-Q parameters come from cache/sticky_fits_by_block.csv (3 restarts); LR = 5-lag Beron-style history logistic regression per block.
- The first-5-sessions window and the first5 - last5 re-acquisition cost were screened separately (explore_within_animal_tracking.py) and were not reliable at the individual level, which is why whole-block scores are used here.

### S3_10 — Individual age slopes are reproducible
`section3_lifespan/figures/S3_10_individual_slope_reliability.svg`  (see svg)

For the top measures, each mouse's slope vs age from its odd-numbered blocks against the slope from its even-numbered blocks; ρ across mice; identity line; sex colour.

Data: `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`; `section3_lifespan/cache/sticky_fits_by_block.csv`

Key numbers:
- accuracy: ICC 0.59, split-half rho 0.68 (p 8.3e-08), median slope +0.0020/10 wk, 64% positive
- reward rate: ICC 0.50, split-half rho 0.64 (p 1.15e-06), median slope +0.0021/10 wk, 62% positive
- Bias occupancy (L+R): ICC 0.58, split-half rho 0.63 (p 1.95e-06), median slope -0.0009/10 wk, 44% positive
- Exploitation occupancy: ICC 0.42, split-half rho 0.60 (p 7.56e-06), median slope +0.0038/10 wk, 67% positive
- win-stay: ICC 0.41, split-half rho 0.60 (p 8.08e-06), median slope +0.0031/10 wk, 83% positive
- median trial duration (s): ICC 0.55, split-half rho 0.56 (p 2.99e-05), median slope -0.0044/10 wk, 19% positive
- late-block accuracy: ICC 0.56, split-half rho 0.55 (p 4.62e-05), median slope +0.0055/10 wk, 56% positive
- switch rate: ICC 0.57, split-half rho 0.50 (p 0.000299), median slope -0.0034/10 wk, 31% positive
- Left-bias occupancy: ICC 0.66, split-half rho 0.48 (p 0.000542), median slope -0.0020/10 wk, 47% positive
- lose-switch: ICC 0.63, split-half rho 0.47 (p 0.000723), median slope -0.0039/10 wk, 41% positive
- switch after 2 same-side losses: ICC 0.61, split-half rho 0.44 (p 0.00167), median slope -0.0022/10 wk, 42% positive
- Right-bias occupancy: ICC 0.72, split-half rho 0.44 (p 0.00189), median slope +0.0004/10 wk, 52% positive
- mean run length: ICC 0.39, split-half rho 0.43 (p 0.00213), median slope +0.2236/10 wk, 67% positive
- Random-explore occupancy: ICC 0.55, split-half rho 0.43 (p 0.00225), median slope -0.0003/10 wk, 39% positive
- sticky-Q κ: ICC 0.62, split-half rho 0.43 (p 0.00252), median slope +0.0281/10 wk, 64% positive
- state-transition rate: ICC 0.62, split-half rho 0.41 (p 0.00353), median slope -0.0008/10 wk, 44% positive
- LR policy entropy (bits): ICC 0.61, split-half rho 0.41 (p 0.00474), median slope -0.0079/10 wk, 31% positive
- Exploitation bout length: ICC 0.62, split-half rho 0.40 (p 0.00528), median slope +0.0735/10 wk, 62% positive
- Directed-explore occupancy: ICC 0.61, split-half rho 0.39 (p 0.00682), median slope -0.0008/10 wk, 38% positive
- LR side bias |b0|: ICC 0.52, split-half rho 0.38 (p 0.00768), median slope -0.0026/10 wk, 48% positive
- Exploration bout length: ICC 0.34, split-half rho 0.38 (p 0.00743), median slope -0.0194/10 wk, 23% positive

Caveats:
- Unit = one (mouse, retrain) block scored on all its 80-20 sessions (>= 5 sessions); slopes need >= 3 blocks at retrain >= 1, so the trajectory analyses cover the re-exposed subset of mice only.
- Age and task exposure (retrain number) are confounded within animal; a within-animal slope is a slope over age-and-practice. Direction differences BETWEEN animals (the fingerprint) are not explained by shared practice effects.
- Split-half reliability uses odd vs even blocks in age order; permutation null shuffles ages within mouse (200 permutations).
- Selection rule: split-half p < 0.05 and ICC >= 0.3 and permutation p < 0.05; ranked by split-half rho.
- Sticky-Q parameters come from cache/sticky_fits_by_block.csv (3 restarts); LR = 5-lag Beron-style history logistic regression per block.
- The first-5-sessions window and the first5 - last5 re-acquisition cost were screened separately (explore_within_animal_tracking.py) and were not reliable at the individual level, which is why whole-block scores are used here.

### S3_11 — Aging fingerprints
`section3_lifespan/figures/S3_11_trajectory_fingerprints.svg`  (see svg)

Heatmap of z-scored age slopes (mice × the 12 most reliable measures), hierarchically clustered; sex bar on the left. Red = measure rises with that mouse's age, blue = falls.

Data: `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`; `section3_lifespan/cache/sticky_fits_by_block.csv`

Key numbers:
- accuracy: ICC 0.59, split-half rho 0.68 (p 8.3e-08), median slope +0.0020/10 wk, 64% positive
- reward rate: ICC 0.50, split-half rho 0.64 (p 1.15e-06), median slope +0.0021/10 wk, 62% positive
- Bias occupancy (L+R): ICC 0.58, split-half rho 0.63 (p 1.95e-06), median slope -0.0009/10 wk, 44% positive
- Exploitation occupancy: ICC 0.42, split-half rho 0.60 (p 7.56e-06), median slope +0.0038/10 wk, 67% positive
- win-stay: ICC 0.41, split-half rho 0.60 (p 8.08e-06), median slope +0.0031/10 wk, 83% positive
- median trial duration (s): ICC 0.55, split-half rho 0.56 (p 2.99e-05), median slope -0.0044/10 wk, 19% positive
- late-block accuracy: ICC 0.56, split-half rho 0.55 (p 4.62e-05), median slope +0.0055/10 wk, 56% positive
- switch rate: ICC 0.57, split-half rho 0.50 (p 0.000299), median slope -0.0034/10 wk, 31% positive
- Left-bias occupancy: ICC 0.66, split-half rho 0.48 (p 0.000542), median slope -0.0020/10 wk, 47% positive
- lose-switch: ICC 0.63, split-half rho 0.47 (p 0.000723), median slope -0.0039/10 wk, 41% positive
- switch after 2 same-side losses: ICC 0.61, split-half rho 0.44 (p 0.00167), median slope -0.0022/10 wk, 42% positive
- Right-bias occupancy: ICC 0.72, split-half rho 0.44 (p 0.00189), median slope +0.0004/10 wk, 52% positive
- mean run length: ICC 0.39, split-half rho 0.43 (p 0.00213), median slope +0.2236/10 wk, 67% positive
- Random-explore occupancy: ICC 0.55, split-half rho 0.43 (p 0.00225), median slope -0.0003/10 wk, 39% positive
- sticky-Q κ: ICC 0.62, split-half rho 0.43 (p 0.00252), median slope +0.0281/10 wk, 64% positive
- state-transition rate: ICC 0.62, split-half rho 0.41 (p 0.00353), median slope -0.0008/10 wk, 44% positive
- LR policy entropy (bits): ICC 0.61, split-half rho 0.41 (p 0.00474), median slope -0.0079/10 wk, 31% positive
- Exploitation bout length: ICC 0.62, split-half rho 0.40 (p 0.00528), median slope +0.0735/10 wk, 62% positive
- Directed-explore occupancy: ICC 0.61, split-half rho 0.39 (p 0.00682), median slope -0.0008/10 wk, 38% positive
- LR side bias |b0|: ICC 0.52, split-half rho 0.38 (p 0.00768), median slope -0.0026/10 wk, 48% positive
- Exploration bout length: ICC 0.34, split-half rho 0.38 (p 0.00743), median slope -0.0194/10 wk, 23% positive

Caveats:
- Unit = one (mouse, retrain) block scored on all its 80-20 sessions (>= 5 sessions); slopes need >= 3 blocks at retrain >= 1, so the trajectory analyses cover the re-exposed subset of mice only.
- Age and task exposure (retrain number) are confounded within animal; a within-animal slope is a slope over age-and-practice. Direction differences BETWEEN animals (the fingerprint) are not explained by shared practice effects.
- Split-half reliability uses odd vs even blocks in age order; permutation null shuffles ages within mouse (200 permutations).
- Selection rule: split-half p < 0.05 and ICC >= 0.3 and permutation p < 0.05; ranked by split-half rho.
- Sticky-Q parameters come from cache/sticky_fits_by_block.csv (3 restarts); LR = 5-lag Beron-style history logistic regression per block.
- The first-5-sessions window and the first5 - last5 re-acquisition cost were screened separately (explore_within_animal_tracking.py) and were not reliable at the individual level, which is why whole-block scores are used here.

### S3_12 — Example animals
`section3_lifespan/figures/S3_12_example_trajectories.svg`  (see svg)

Per-block trajectories vs age for the four mice with the most extreme validated slopes on 'accuracy', shown for the top three measures, over all mice in grey.

Data: `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`; `section3_lifespan/cache/sticky_fits_by_block.csv`

Key numbers:
- accuracy: ICC 0.59, split-half rho 0.68 (p 8.3e-08), median slope +0.0020/10 wk, 64% positive
- reward rate: ICC 0.50, split-half rho 0.64 (p 1.15e-06), median slope +0.0021/10 wk, 62% positive
- Bias occupancy (L+R): ICC 0.58, split-half rho 0.63 (p 1.95e-06), median slope -0.0009/10 wk, 44% positive
- Exploitation occupancy: ICC 0.42, split-half rho 0.60 (p 7.56e-06), median slope +0.0038/10 wk, 67% positive
- win-stay: ICC 0.41, split-half rho 0.60 (p 8.08e-06), median slope +0.0031/10 wk, 83% positive
- median trial duration (s): ICC 0.55, split-half rho 0.56 (p 2.99e-05), median slope -0.0044/10 wk, 19% positive
- late-block accuracy: ICC 0.56, split-half rho 0.55 (p 4.62e-05), median slope +0.0055/10 wk, 56% positive
- switch rate: ICC 0.57, split-half rho 0.50 (p 0.000299), median slope -0.0034/10 wk, 31% positive
- Left-bias occupancy: ICC 0.66, split-half rho 0.48 (p 0.000542), median slope -0.0020/10 wk, 47% positive
- lose-switch: ICC 0.63, split-half rho 0.47 (p 0.000723), median slope -0.0039/10 wk, 41% positive
- switch after 2 same-side losses: ICC 0.61, split-half rho 0.44 (p 0.00167), median slope -0.0022/10 wk, 42% positive
- Right-bias occupancy: ICC 0.72, split-half rho 0.44 (p 0.00189), median slope +0.0004/10 wk, 52% positive
- mean run length: ICC 0.39, split-half rho 0.43 (p 0.00213), median slope +0.2236/10 wk, 67% positive
- Random-explore occupancy: ICC 0.55, split-half rho 0.43 (p 0.00225), median slope -0.0003/10 wk, 39% positive
- sticky-Q κ: ICC 0.62, split-half rho 0.43 (p 0.00252), median slope +0.0281/10 wk, 64% positive
- state-transition rate: ICC 0.62, split-half rho 0.41 (p 0.00353), median slope -0.0008/10 wk, 44% positive
- LR policy entropy (bits): ICC 0.61, split-half rho 0.41 (p 0.00474), median slope -0.0079/10 wk, 31% positive
- Exploitation bout length: ICC 0.62, split-half rho 0.40 (p 0.00528), median slope +0.0735/10 wk, 62% positive
- Directed-explore occupancy: ICC 0.61, split-half rho 0.39 (p 0.00682), median slope -0.0008/10 wk, 38% positive
- LR side bias |b0|: ICC 0.52, split-half rho 0.38 (p 0.00768), median slope -0.0026/10 wk, 48% positive
- Exploration bout length: ICC 0.34, split-half rho 0.38 (p 0.00743), median slope -0.0194/10 wk, 23% positive

Caveats:
- Unit = one (mouse, retrain) block scored on all its 80-20 sessions (>= 5 sessions); slopes need >= 3 blocks at retrain >= 1, so the trajectory analyses cover the re-exposed subset of mice only.
- Age and task exposure (retrain number) are confounded within animal; a within-animal slope is a slope over age-and-practice. Direction differences BETWEEN animals (the fingerprint) are not explained by shared practice effects.
- Split-half reliability uses odd vs even blocks in age order; permutation null shuffles ages within mouse (200 permutations).
- Selection rule: split-half p < 0.05 and ICC >= 0.3 and permutation p < 0.05; ranked by split-half rho.
- Sticky-Q parameters come from cache/sticky_fits_by_block.csv (3 restarts); LR = 5-lag Beron-style history logistic regression per block.
- The first-5-sessions window and the first5 - last5 re-acquisition cost were screened separately (explore_within_animal_tracking.py) and were not reliable at the individual level, which is why whole-block scores are used here.

### S3_13 — Age and exposure effects separated
`section3_lifespan/figures/S3_13_age_vs_exposure_effects.svg`  (12.5 x 11)

Per measure (z-scored across blocks): mixed-model effect of age per 10 weeks with exposure held fixed (left) and of one re-exposure with age held fixed (right), 95 % CI, random intercept per mouse, sex covariate; small open marker = naive age-only slope.

Data: `section3_lifespan/cache/individual_block_scores.csv`

Key numbers:
- accuracy: age -0.19 SD/10wk (p 1.8e-06) | exposure +0.33 SD/re-exposure (p 3.8e-10) | naive age +0.04
- reward rate: age -0.17 SD/10wk (p 2.6e-05) | exposure +0.32 SD/re-exposure (p 2.39e-09) | naive age +0.05
- Bias occupancy (L+R): age +0.17 SD/10wk (p 2.51e-05) | exposure -0.28 SD/re-exposure (p 1.78e-07) | naive age -0.02
- Exploitation occupancy: age -0.15 SD/10wk (p 3.69e-05) | exposure +0.34 SD/re-exposure (p 2.08e-11) | naive age +0.07
- win-stay: age -0.12 SD/10wk (p 0.000861) | exposure +0.36 SD/re-exposure (p 1.9e-12) | naive age +0.12
- median trial duration (s): age +0.07 SD/10wk (p 0.0857) | exposure -0.28 SD/re-exposure (p 2.22e-07) | naive age -0.12
- late-block accuracy: age -0.19 SD/10wk (p 8.19e-07) | exposure +0.35 SD/re-exposure (p 4.75e-11) | naive age +0.04
- switch rate: age +0.00 SD/10wk (p 0.977) | exposure -0.12 SD/re-exposure (p 0.0248) | naive age -0.08
- Left-bias occupancy: age +0.10 SD/10wk (p 0.0138) | exposure -0.18 SD/re-exposure (p 0.000699) | naive age -0.03
- lose-switch: age -0.08 SD/10wk (p 0.0331) | exposure +0.06 SD/re-exposure (p 0.277) | naive age -0.04
- switch after 2 same-side losses: age -0.14 SD/10wk (p 0.000576) | exposure +0.19 SD/re-exposure (p 0.000404) | naive age -0.01
- Right-bias occupancy: age -0.02 SD/10wk (p 0.524) | exposure +0.07 SD/re-exposure (p 0.209) | naive age +0.02
- mean run length: age +0.01 SD/10wk (p 0.889) | exposure +0.01 SD/re-exposure (p 0.879) | naive age +0.01
- Random-explore occupancy: age +0.14 SD/10wk (p 0.000385) | exposure -0.26 SD/re-exposure (p 1.62e-06) | naive age -0.03
- sticky-Q κ: age +0.07 SD/10wk (p 0.0686) | exposure -0.04 SD/re-exposure (p 0.506) | naive age +0.05
- state-transition rate: age -0.13 SD/10wk (p 0.00132) | exposure +0.17 SD/re-exposure (p 0.0014) | naive age -0.01
- LR policy entropy (bits): age -0.01 SD/10wk (p 0.725) | exposure -0.07 SD/re-exposure (p 0.167) | naive age -0.07
- Exploitation bout length: age +0.10 SD/10wk (p 0.0147) | exposure -0.11 SD/re-exposure (p 0.0432) | naive age +0.02
- Directed-explore occupancy: age -0.07 SD/10wk (p 0.0682) | exposure +0.04 SD/re-exposure (p 0.511) | naive age -0.05
- LR side bias |b0|: age +0.12 SD/10wk (p 0.00213) | exposure -0.20 SD/re-exposure (p 0.000221) | naive age -0.01
- Exploration bout length: age +0.10 SD/10wk (p 0.0109) | exposure -0.30 SD/re-exposure (p 8.86e-09) | naive age -0.10
- median ITI (s): age -0.12 SD/10wk (p 0.00102) | exposure -0.10 SD/re-exposure (p 0.033) | naive age -0.19
- LR reward weight lag 1: age -0.18 SD/10wk (p 3.32e-07) | exposure +0.37 SD/re-exposure (p 4.21e-14) | naive age +0.06
- LR choice weight lag 1: age -0.10 SD/10wk (p 0.0064) | exposure +0.33 SD/re-exposure (p 8.68e-10) | naive age +0.12

Caveats:
- Exposure entered linearly over re-exposures 1-6; retrain 0 (acquisition) excluded.
- Individual (within-animal) slopes cannot be deconfounded: age and exposure are collinear within a mouse.
- Robustness (cache/deconfound_robustness.csv): the age effects keep their sign and size when cohort is added as a factor and when the model is fit within the KM cohort alone (37 mice, 181 blocks, start ages 10-82 wk, r(age, exposure) = 0.64), so they are not a between-cohort batch effect. Within KM, kappa rises with age (+0.16 SD/10 wk, p = 0.008) and ITI falls with age but not with exposure.

### S3_14 — Matched exposure and matched age
`section3_lifespan/figures/S3_14_matched_exposure_and_age.svg`  (13 x 7.6)

Top: first re-exposure only (one block per mouse), value vs age with OLS line and Spearman rho. Bottom: blocks from mice aged 60-90 weeks, value vs re-exposure number, mean ± SEM per level.

Data: `section3_lifespan/cache/individual_block_scores.csv`

Key numbers:
- matched-age band 60-90 wk: 142 blocks; exposure levels {1: 8, 2: 18, 3: 17, 4: 54, 5: 38, 6: 7}
- first re-exposure blocks: 95 mice

Caveats:
- Model-free views; sex/cohort still covary with age in the top row.
- Robustness (cache/deconfound_robustness.csv): the age effects keep their sign and size when cohort is added as a factor and when the model is fit within the KM cohort alone (37 mice, 181 blocks, start ages 10-82 wk, r(age, exposure) = 0.64), so they are not a between-cohort batch effect. Within KM, kappa rises with age (+0.16 SD/10 wk, p = 0.008) and ITI falls with age but not with exposure.

### S3_15 — Is the aging state signature lower accuracy relabeled?
`section3_lifespan/figures/S3_15_artifact_control.svg`  (11.5 x 7.2)

Age effect per state measure: as fitted; with block accuracy as a covariate; and for a frozen young policy (5-lag history LR fit on each mouse's first re-exposure) replayed with its own history through the real schedules of all its blocks and classified identically (5 seeds).

Data: `section3_lifespan/cache/individual_block_scores.csv`; `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`

Key numbers:
- Exploitation occupancy: raw age -0.15 (p 3.69e-05) | accuracy-adjusted -0.02 (p 0.444) | frozen replay -0.01 (p 0.758)
- Bias occupancy (L+R): raw age +0.17 (p 2.51e-05) | accuracy-adjusted -0.01 (p 0.0509) | frozen replay +0.03 (p 0.464)
- Left-bias occupancy: raw age +0.10 (p 0.0138) | accuracy-adjusted -0.00 (p 0.978) | frozen replay -0.01 (p 0.478)
- Right-bias occupancy: raw age -0.02 (p 0.524) | accuracy-adjusted -0.01 (p 0.857) | frozen replay +0.02 (p 0.159)
- Directed-explore occupancy: raw age -0.07 (p 0.0682) | accuracy-adjusted +0.05 (p 0.12) | frozen replay +0.01 (p 0.413)
- Random-explore occupancy: raw age +0.14 (p 0.000385) | accuracy-adjusted -0.00 (p 0.814) | frozen replay -0.09 (p 0.0145)
- state-transition rate: raw age -0.13 (p 0.00132) | accuracy-adjusted +0.01 (p 0.607)
- Exploitation bout length: raw age +0.10 (p 0.0147) | accuracy-adjusted -0.01 (p 0.755)
- Exploration bout length: raw age +0.10 (p 0.0109) | accuracy-adjusted +0.10 (p 0.00666)
- LR reward weight lag 1: raw age -0.18 (p 3.32e-07) | accuracy-adjusted -0.08 (p 0.00366)
- LR choice weight lag 1: raw age -0.10 (p 0.0064) | accuracy-adjusted -0.14 (p 0.000121)
- LR side bias |b0|: raw age +0.12 (p 0.00213) | accuracy-adjusted +0.02 (p 0.581)
- win-stay: raw age -0.12 (p 0.000861) | accuracy-adjusted -0.12 (p 0.0016)
- switch after 2 same-side losses: raw age -0.14 (p 0.000576) | accuracy-adjusted +0.03 (p 0.103)
- sticky-Q κ: raw age +0.07 (p 0.0686) | accuracy-adjusted -0.05 (p 0.0433)
- median ITI (s): raw age -0.12 (p 0.00102) | accuracy-adjusted -0.13 (p 0.000418)

Caveats:
- Replay: 65 mice with >= 3 re-exposure blocks; policy fit on the first re-exposure block only; rewards 80-20 Bernoulli on the real per-session Target sequences.
- Accuracy adjustment removes any age effect that is a linear function of accuracy; residual age effects on state measures are not relabeling of performance.
- Frozen agent cannot age: its age coefficient measures what schedules/environment alone produce.

### S3_16 — Practice gains by age
`section3_lifespan/figures/S3_16_practice_by_age.svg`  (12.5 x 7.2)

Left: age × exposure interaction per measure (mixed model y ~ age*exposure + sex, mouse random intercept; centred). Right: model-implied curves across re-exposures at 30, 60 and 100 weeks for accuracy and the lag-1 reward weight.

Data: `section3_lifespan/cache/individual_block_scores.csv`

Key numbers:
- accuracy: interaction -0.013 SD per (10 wk × re-exposure), p 0.0862; age -0.20, exposure +0.36
- reward rate: interaction -0.018 SD per (10 wk × re-exposure), p 0.0312; age -0.19, exposure +0.36
- Exploitation occupancy: interaction -0.020 SD per (10 wk × re-exposure), p 0.0271; age -0.17, exposure +0.38
- Bias occupancy (L+R): interaction +0.009 SD per (10 wk × re-exposure), p 0.254; age +0.18, exposure -0.30
- win-stay: interaction -0.031 SD per (10 wk × re-exposure), p 0.000216; age -0.16, exposure +0.42
- lose-switch: interaction +0.005 SD per (10 wk × re-exposure), p 0.538; age -0.08, exposure +0.05
- switch after 2 same-side losses: interaction -0.004 SD per (10 wk × re-exposure), p 0.596; age -0.14, exposure +0.20
- LR reward weight lag 1: interaction -0.026 SD per (10 wk × re-exposure), p 0.00107; age -0.21, exposure +0.43
- LR choice weight lag 1: interaction -0.020 SD per (10 wk × re-exposure), p 0.0198; age -0.13, exposure +0.37
- LR side bias |b0|: interaction -0.013 SD per (10 wk × re-exposure), p 0.145; age +0.11, exposure -0.17
- sticky-Q κ: interaction -0.006 SD per (10 wk × re-exposure), p 0.448; age +0.06, exposure -0.02
- median ITI (s): interaction +0.004 SD per (10 wk × re-exposure), p 0.555; age -0.11, exposure -0.11
- median trial duration (s): interaction +0.031 SD per (10 wk × re-exposure), p 2.62e-05; age +0.11, exposure -0.35
- accuracy: Spearman(start age, own practice slope) rho +0.01, p 0.919, n 64
- LR reward weight lag 1: Spearman(start age, own practice slope) rho +0.13, p 0.311, n 64
- win-stay: Spearman(start age, own practice slope) rho +0.11, p 0.396, n 64
- Exploitation occupancy: Spearman(start age, own practice slope) rho +0.02, p 0.897, n 64

Caveats:
- Interaction estimated on 418 re-exposure blocks; age and exposure centred at their means, so main effects are evaluated at the average block.
- Within-animal practice slopes vs start age use mice with >= 3 re-exposure blocks.

### S3_17 — Aging fingerprints vs serum biology
`section3_lifespan/figures/S3_17_fingerprint_vs_biology.svg`  (13 x 7.4)

PC1 of the fingerprint (z-scored age slopes, 12 measures) with loadings; PC1 vs serum Hr (primary); exploratory grid of measure slopes x log2 markers, partial Spearman adjusted for age at collection and sex.

Data: `section3_lifespan/cache/individual_slopes_per_mouse.csv`; `/Users/kevinmastro/Documents/Github/thyroid_aging_behavior/data/processed/animal_table.csv`

Key numbers:
- Hr (log2): partial rho -0.07, p 0.678, Holm 1.000, n 36
- inflammation score: partial rho +0.10, p 0.571, Holm 1.000, n 36
- thyroid-target score: partial rho -0.18, p 0.296, Holm 0.887, n 36
- secondary grid 84 tests, min FDR q 0.02, 8 nominal p<0.05

Caveats:
- ELISA markers were measured at the end of life, after the behaviour; collection batch is confounded with sex/cohort (thyroid repo decisions.md).
- n is small (ELISA mice with >= 3 re-exposure blocks); treat as hypothesis-generating.

### S3_18 — Sex versus schedule
`section3_lifespan/figures/S3_18_sex_within_schedule.svg`  (16 x 6.6)

Left: fingerprint PC1 for KM males, Female_aging males and Female_aging females. Middle: PC1 vs age at first re-exposure. Right: male minus female difference in the age slope within the Female_aging cohort (mixed model y ~ age*sex + exposure).

Data: `section3_lifespan/cache/individual_slopes_per_mouse.csv`; `section3_lifespan/cache/individual_block_scores.csv`

Key numbers:
- PC1 vs age at first re-exposure: Spearman rho -0.06, p 0.6634, n 64; within KM males rho -0.27
- PC1 medians: {'FC female': 0.54, 'FC male': 0.87, 'KM male': -0.94}
- Mann-Whitney: {'FC male vs FC female': 0.7480059388685767, 'FC male vs KM male': 0.011923593472716099, 'FC female vs KM male': 0.002122947249675116}
- Fisher sex x cluster within FC p = 0.294
- cluster crosstab: {1: {'FC female': 24, 'FC male': 9, 'KM male': 30}, 2: {'FC female': 0, 'FC male': 1, 'KM male': 0}}
- accuracy: male-female age-slope difference -0.00 SD/10 wk (p 0.955); female age slope -0.17 (p 0.19)
- Bias occupancy (L+R): male-female age-slope difference -0.01 SD/10 wk (p 0.917); female age slope +0.05 (p 0.683)
- Exploitation occupancy: male-female age-slope difference -0.02 SD/10 wk (p 0.65); female age slope -0.15 (p 0.204)
- win-stay: male-female age-slope difference -0.12 SD/10 wk (p 0.0147); female age slope -0.30 (p 0.00973)
- LR reward weight lag 1: male-female age-slope difference -0.03 SD/10 wk (p 0.505); female age slope -0.35 (p 0.00482)
- switch after 2 same-side losses: male-female age-slope difference +0.03 SD/10 wk (p 0.562); female age slope -0.06 (p 0.648)
- sticky-Q κ: male-female age-slope difference -0.03 SD/10 wk (p 0.604); female age slope -0.09 (p 0.482)
- median ITI (s): male-female age-slope difference +0.12 SD/10 wk (p 0.00348); female age slope -0.25 (p 0.0328)
- median trial duration (s): male-female age-slope difference +0.12 SD/10 wk (p 0.00949); female age slope +0.20 (p 0.128)

Caveats:
- Only 12 FC males; the within-cohort sex test is low-powered.
- KM males started at a wide range of ages; FC started at 11-30 wk.

### S3_19 — Aging acts in steady state, not at the reversal
`section3_lifespan/figures/S3_19_block_position.svg`  (13 x 6.2)

Left: mixed-model age and exposure effects on P(high side) in block-position bins and on trials-to-criterion. Right: reversal-aligned accuracy for age terciles among first- and second-re-exposure blocks.

Data: `section3_lifespan/cache/trials_classified_marmoset_thresholds.parquet`

Key numbers:
- 1-2: age +0.15 SD/10 wk (p 4.04e-05); exposure -0.32 SD (p 9.66e-10); n 425
- 3-5: age -0.06 SD/10 wk (p 0.112); exposure +0.13 SD (p 0.016); n 425
- 6-10: age -0.19 SD/10 wk (p 1.22e-06); exposure +0.34 SD (p 7.53e-11); n 425
- 11-20: age -0.19 SD/10 wk (p 9.61e-07); exposure +0.34 SD (p 4.86e-11); n 425
- 21+: age -0.16 SD/10 wk (p 7.23e-05); exposure +0.29 SD (p 5.7e-08); n 425
- trials to criterion: age +0.17 SD/10 wk (p 1.25e-05); exposure -0.30 SD (p 1.53e-08); n 425
- terciles: {'min': {'middle': 37.0, 'old': 57.0, 'young': 18.0}, 'max': {'middle': 57.0, 'old': 106.0, 'young': 37.0}, 'size': {'middle': 63, 'old': 63, 'young': 63}}

Caveats:
- Trials-to-criterion = first position with running 5-trial accuracy >= 0.8, capped at 30 for blocks that never reach it (blocks with < 10 trials excluded).
- Right panel is descriptive (not exposure-adjusted beyond restricting to re-exposures 1-2).

### S3_20 — Which part of the policy ages
`section3_lifespan/figures/S3_20_policy_anatomy.svg`  (18 x 11)

Same-animal comparison: each mouse's earliest vs latest re-exposure block with the population practice effect removed, real units, mean ± SEM across mice. A: weight given to a reward k trials back. B: P(stay) after 1-3 rewards in a row. C: P(switch) after 1-3 losses in a row. D-E: accuracy and win-stay by session third. F: real accuracy vs each mouse's fitted policy replayed on identical schedules. Mixed-model statistics are in cache/policy_deep_*.csv.

Data: `cache/individual_block_scores.csv`; `cache/trials_classified_marmoset_thresholds.parquet`

Key numbers:
- reward_weight_age_effects_lag1_5
- choice_weight_age_effects_lag1_5
- stay_after_3_rewarded_age
- stay_after_3_rewarded_p
- accuracy_age_by_third
- winstay_age_by_third
- timing_adjusted
- policy_implied_age_pp_per_10wk
- policy_implied_exposure_pp
- sticky_Q

### S3_21 — Individual aging trajectories: variance, significance, predictors, shape
`section3_lifespan/figures/S3_21_individual_deep.svg`  (18 x 11)

A-B: one line per mouse, win-stay and accuracy across age with the practice effect removed; red = significant individual decline (exact permutation), dashed = population average. C: number of mice with a significant change per measure, dotted = chance. D-E: mice grouped by their first-exposure block converge with age (win-stay, ITI). F: first-block ITI predicts later win-stay decline. Model statistics are in cache/individual_deep_*.csv.

Data: `cache/individual_block_scores.csv`

Key numbers:
- random_slopes
- counts
- counts_raw
- level_vs_slope
- early_predictors_q_lt_0_1
- quadratic
- level_to_slope_adjusted

### S3_22 — Per-mouse age slopes from sessions, with bootstrap confidence intervals
`section3_lifespan/figures/S3_22_session_inference.svg`  (16 x 12)

A-B: one row per mouse, slope of practice-adjusted win-stay / accuracy across its sessions vs age, block-cluster bootstrap 95% CI. C: mice significant by method. D: agreement with the block-level exact permutation analysis.

Data: `cache/trials_classified_marmoset_thresholds.parquet`; `cache/individual_block_scores.csv`; `cache/individual_deep_B_per_mouse_slopes.csv`

Key numbers:
- counts
- agreement
- session_exposure_effects_raw

### S3_23 — Is the late-session win-stay deficit satiety or time on task?
`section3_lifespan/figures/S3_23_satiety.svg`  (18 x 11.5)

Same mice earliest vs latest block. A: win-stay by trial number. B: by rewards collected so far. C: older-minus-younger gap by trial number for trials with fewer vs more rewards collected. D-E: ITI and pausing through the session. F: mixed model with age x trial number and age x rewards-so-far interactions.

Data: `cache/trials_classified_marmoset_thresholds.parquet`; `cache/individual_block_scores.csv`

Key numbers:
- interaction_age_x_trialnumber
- interaction_age_x_rewards
- winstay_by_trialbin
- gap_by_trialbin_rewardhalf

### S3_24 — Can the first block predict who will decline?
`section3_lifespan/figures/S3_24_predict_decline.svg`  (16 x 12.5)

A: held-out predictions vs actual later win-stay slope. B: held-out R2 per target for confounds-only, behaviour-only and combined features. C: standardized ridge weights for the win-stay slope. D: ROC for classifying significant win-stay decliners.

Data: `cache/individual_block_scores.csv`; `cache/individual_deep_B_per_mouse_slopes.csv`; `cache/sticky_fits_by_block.csv`

Key numbers:
- heldout
- auc
- coef_winstay

### S3_25 — What aging costs in rewards
`section3_lifespan/figures/S3_25_reward_cost.svg`  (16 x 12.5)

A: rewards per 100 trials by age tercile, real vs replayed fitted strategies, practice removed. B: same mice earliest vs latest block, rewards per typical session. C: per-mouse change. D: replayed rewards per 100 trials vs age with the mixed-model cost per year.

Data: `cache/policy_deep_block_features.csv`; `cache/trials_classified_marmoset_thresholds.parquet`

Key numbers:
- models
- per_year_rewards_per_100_trials
- per_year_rewards_per_session
- same_mice
- mean_session_length

### S3_26 — Where the age effect comes from: raw trajectories, between vs within mice, retention gaps
`section3_lifespan/figures/S3_26_identification.svg`  (18 x 11.5)

A: raw accuracy by re-exposure for KM start groups and the other cohorts. B: same mice raw earliest vs latest, young vs old starters. C: between-mouse mean accuracy vs mean age. D: within-mouse deviations (age and practice collinear). E-F: change since previous block vs gap length.

Data: `cache/individual_block_scores.csv`; `cache/sticky_fits_by_block.csv`; `cache/trials_classified_marmoset_thresholds.parquet`

Key numbers:
- within_mouse_r_age_exposure_median
- mundlak
- gap
- startgroup_inference
- truncation
- attrition
- attrition_note

### S3_27 — Lapses, outcome sensitivity and logit-scale win-stay
`section3_lifespan/figures/S3_27_lapse_model.svg`  (16 x 12)

A: lapse rate, same mice earliest vs latest, raw. B: reward kernel with and without the lapse term. C: lapse vs age, all blocks. D: win-stay on the logit scale and the level-vs-slope test on that scale.

Data: `cache/trials_classified_marmoset_thresholds.parquet`; `cache/individual_block_scores.csv`

Key numbers:
- models
- level_vs_slope_logit
- level_vs_slope_prob
- median_lapse

### S3_28 — Does the first-block predictor transfer across cohorts?
`section3_lifespan/figures/S3_28_crosscohort_prediction.svg`  (18 x 6.5)

A-B: ridge model trained on one cohort, tested on the other, for the practice-adjusted win-stay slope. C: held-out R2 for all targets, cross-cohort vs pooled leave-one-mouse-out.

Data: `cache/individual_block_scores.csv`; `cache/sticky_fits_by_block.csv`

Key numbers:
- results

Builder notes:
- manifest_artifact.json: classifier-artifact control for the aging signature
- manifest_biology.json: fingerprint x biology
- manifest_crosscohort.json: cohort-held-out test of the first-block predictor (H6)
- manifest_deconfound.json: age vs exposure deconfounding
- manifest_identification.json: identification of the age effect (H1, H2, H4, H5)
- manifest_individual.json: individual-trajectory analysis
- manifest_individual_deep.json: individual trajectories, deeper
- manifest_lapse.json: trial-level lapse model and logit win-stay (H3)
- manifest_plasticity.json: age x exposure interaction
- manifest_policy_deep.json: anatomy of the policy-level aging effect
- manifest_position.json: where in the block aging acts
- manifest_predict.json: out-of-sample prediction of individual slopes from the first block
- manifest_reward_cost.json: reward cost of aging in reward units
- manifest_satiety.json: within-session satiety vs time-on-task
- manifest_session_inference.json: session-level per-mouse inference
- manifest_sex.json: sex vs schedule
