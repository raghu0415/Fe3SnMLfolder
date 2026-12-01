# Sensitivity of the growth optimum to the Holistic Score weights

This folder answers Referee 3, Q3: does the optimal growth window move if the
weights in Eq. 1 (RHEED 50%, EDS 25%, XRD 25%) are changed?

Files:
- `SI_weight_sensitivity.png` / `.pdf`: the SI figure.
- `sweep_eq1.csv`: one row per Eq. 1 weighting (231 rows).
- `sweep_eq2.csv`: one row per Eq. 2 RHEED-penalty weighting (84 rows).
- `rf_vs_gpr.csv`: LOOCV MAE of RF and GPR for 66 Eq. 1 weightings.
- Scripts are in `src/sensitivity/`: `common.py`, `baseline.py`, `sweep.py`, `sweep2.py`, `fig.py`.

## Method

**Inputs.** The 21 growths in `data/processed/active_learning_data.csv`. The three
sub-scores are recomputed exactly as in `activefeatures.py`:
- S_RHEED = 100 × (1 − penalty), penalty = 0.40·side FWHM + 0.20·mean width
  + 0.20·centre FWHM + 0.20·curve variance (all min-max scaled).
- S_EDS = 100 × exp(−(Fe:Sn − 3.0)² / (2·0.5²)).
- S_XRD = 100 × exp(−FWHM² / (2·1.5²)).

**Baseline check.** With the paper's weights the recomputed Score_Holistic matches
the CSV exactly. LOOCV MAE = 10.14 (paper: 10.16; the small gap is likely a
scikit-learn version difference). Feature importances: power 0.41, substrate 0.37,
flux 0.22, as in the paper.

**Weight sweep (Eq. 1).** All combinations of w_R + w_E + w_X = 1 in steps of 0.05
(231 weightings). For each weighting:
1. Recompute S_total = w_R·S_RHEED + w_E·S_EDS + w_X·S_XRD for all 21 films.
2. Train the Random Forest exactly as in `fig2.py` (100 trees, max depth 3,
   inputs: flux ratio, filament power, substrate score).
3. Predict over a 120 × 120 grid of flux ratio (0.42–1.34) and filament power
   (3.06–4.75 W), with the substrate score fixed at its best measured value.
4. The **predicted optimum** is the grid point with the highest predicted mean score.
5. Repeat with 5 random seeds (0, 1, 2, 3, 42) and average the optimum location.

We use the predicted mean, not the EI maximum. EI marks where to sample next, so it
moves by design. The predicted mean marks where the model expects the best films.

**Eq. 2 sweep.** Eq. 1 fixed at 50/25/25. The four RHEED penalty weights vary in
steps of 0.1, each ≥ 0.1 (84 weightings), with 3 seeds each.

## What the figure shows

**(a) How far the optimum moves.** Each square is one weighting (x = w_R,
y = w_E, w_X = 1 − w_R − w_E). Colour is the distance between that weighting's
optimum and the paper's, with each axis scaled by its range
(power / 1.69 W, flux / 0.92). Light = small shift, dark = large shift.
The star marks the paper's 50/25/25. The dashed triangle encloses weightings
where all three weights are at least 0.1.

**(b) How much the film ranking changes.** Same layout. Colour is the Spearman
rank correlation between the 21 films' scores under that weighting and under the
paper's weighting. Dark = ranking kept.

**(c) Predicted optimum, 231 weightings.** Each filled dot is the optimum for one
weighting. Light dots have w_E > 0.1, dark dots have w_E ≤ 0.1. Grey open circles
are the 21 measured growths. The dashed box is the plateau region used for
counting: 3.3–3.9 W and flux ratio 0.65–0.95. This box is our definition, drawn
around the paper's optimum (~3.6 W, ~0.8). The count printed on the panel uses
only weightings with w_E > 0.1.

## Results

- **w_E > 0.1 (the count in panel c):** 143 of 171 optima fall inside the plateau
  (84%), 28 outside.
- **w_E ≤ 0.1:** only 19 of 60 inside. The optimum jumps to ~4.4 W and flux ~0.53.
  This is driven by films 24.3 and 14.3, which have the best RHEED but
  Fe:Sn ≈ 1.5–1.7 (off-stoichiometric). Without the EDS term the score rewards
  smooth films of the wrong composition.
- **Most of the 28 outside points with w_E > 0.1 have w_X ≤ 0.1** (23 of 28).
  There the power stays at ~3.6–3.7 W but the flux ratio drifts to ~1.0–1.1, just
  past the box edge.
- **All three weights > 0.1:** 73 of 78 inside (94%).
- **Eq. 2 penalty weights:** the optimum stays in the box in 74% of the 84
  weightings, and the film ranking barely changes (median ρ = 0.95).
- **RF vs GPR (LOOCV MAE, 66 weightings):** RF is lower in 22 of 66.

## Reproduce

From `fe3snmlodels/`:

```
python src/sensitivity/baseline.py   # check against the paper
python src/sensitivity/sweep.py      # writes sweep_eq1.csv, rf_vs_gpr.csv (~10 min)
python src/sensitivity/sweep2.py     # writes sweep_eq2.csv
python src/sensitivity/fig.py        # draws the figure
```

The scripts write their CSVs and figure to the current folder. Move them to
`reports/sensitivity/` afterwards, or run from there.
