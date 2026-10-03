# Poster plan (48 x 36 in, four columns of 11 in)

Wireframe: `POSTER_MOCKUP.png` (rebuild with `build_poster_mockup.py`; it reports the scale each column needs to fit).
All figures are the SVGs in `section*/figures/`; place the SVG, not the PNG.

| Column | Panel | Headline (poster sentence) | Width on poster |
|---|---|---|---|
| 1 Five strategic states in marmosets | S1_01 | Marmosets progress from visual discrimination to a probabilistic two-armed bandit | 8.4 in |
| | S1_03 | One session cycles through exploitation, exploration and side-bias states | 8.4 in |
| | text box | State definitions (one sentence per state) | full |
| | S1_07a + S1_08 | Win-stay / lose-switch differ by state. State transitions are structured | 4.9 + 3.3 in |
| | S1_10 | Uncertainty pulls marmosets out of Exploitation into exploration | 8.4 in |
| 2 The same classifier in mice | S2_02 | The identical classifier labels mouse sessions | 11 in |
| | S2_04 | Both species exploit less as reward probability falls | 11 in |
| | S2_05 | Exploitation falls at every uncertainty step, in every arm | 11 in |
| | text box | What transfers (states, k-means, Exploitation loss) and what is left off (where it goes; see S2_06 caveat) | full |
| 3 Mouse lifespan: age and practice cancel | S3_01 + S3_02 | 155 mice followed across the lifespan. The same mouse, young and old | 3.7 + 4.7 in |
| | S3_03 | Population-average state occupancy is flat across age ... | 8.5 in |
| | S3_13 | ... because age and practice cancel; at fixed exposure older mice are less accurate, more biased, follow reward less | 8.5 in |
| | S3_15 | The state shifts are the accuracy loss relabeled; the policy change is real | 8.5 in |
| 4 Each mouse ages on its own path | S3_14 | Matched exposure isolates age; matched age isolates practice | 8.0 in |
| | S3_10 | Each mouse's age slope is reproducible (odd vs even blocks) | 8.0 in |
| | S3_11 | Every mouse has its own aging fingerprint; fingerprints cluster by cohort, not sex | 8.0 in |
| | text box | Five take-home points | full |

## Changes from the earlier walkthrough
- Four columns, not three: Section 3 carries seven panels and needed two columns.
- S3_15 added next to S3_13 (the classifier-artifact control belongs beside the result it protects).
- Dropped to fit: S1_02 (trials per task), S1_04 (replaced by a definitions text box), S1_05 and S2_03 (k-means; mention in text), S3_12 (example animals).
- S2_06 stays off the poster.

## If panels need to be larger
Columns 1, 3 and 4 run at 0.73 to 0.77 of column width, so 18 pt figure text prints at about 13 to 14 pt. To restore full width, cut one panel per column: S1_07a + S1_08 in column 1, S3_02 in column 3, S3_14 in column 4 (its message is already in S3_13).

## Optional swaps
- S3_16 (practice helps older mice less) for S3_14 if the audience is aging-focused.
- S3_19 (aging acts in steady state, not at the reversal) is the best single panel for a mechanism discussion but did not fit.
