# Football rating regression improvement log

**IF3070 Dasar Inteligensi Artifisial · Group 15**  
Updated 3 December 2026 (WIB)

The task is to predict a player's overall rating from the competition features. RMSE is the primary metric, measured in rating points. The earlier single-regressor submission scored 0.44528 on Kaggle. The exploratory market-evidence blend scored **0.28564** and falls outside the Kaggle bonus rules. The technical-feature results below are local evaluations.

Implementation lives in `notebooks/regression_modeling.ipynb`, `src/models/linear_regression.py`, and `src/preprocessing/`. Notebook Sections 5–8 cover preparation and evaluation. Sections 9–11 cover the refit, export, and holdout diagnostics.

## Score history

| Model or Experiment | Five-fold development CV | Holdout seed 42 | Holdout seed 87 | Kaggle RMSE |
|---|---:|---:|---:|---:|
| Exact-position linear regression | 0.6013 | 0.5772 | — | 0.56590 |
| Position-masked NumPy regression | 0.4731 | 0.4532 | — | 0.44528 |
| Position imputation and residual correction | 0.4025 | 0.4038 | 0.4024 | 0.38927 |
| Player-profile interactions and rating calibration | 0.3851 | 0.3773 | 0.3801 | 0.36836 |
| Profile model with missing-position reweighting | 0.3835 | 0.3753 | 0.3789 | 0.36798 |
| Profile model with market-value calibration | 0.3298 | 0.32001 | 0.32207 | 0.31180 |
| Equal-weight blend of local density and candidate matching | **0.30357** | **0.29498** | **0.29834** | **0.28564** |

Local scores come from the shared regression dataset. The Kaggle column records scores reported after submission. A dash means the comparison was unrecorded. Development CV used five folds with grouping by player role and league tier where counts permitted. The first split reserved 2,577 of 12,883 labeled players with seed 42. Seed 87 was used to check the two corrected-model configurations on another split. Ridge was used as an objective-matched proxy in development sweeps. The seed-42 submitted configurations were checked with the NumPy solver.

## Step 1 — Establish the linear baseline

A model with common skill weights treats the same attribute as equally informative for every position. Financial variables also span several orders of magnitude.

1. Split the labeled data before fitting the imputer, encoder, and scaler. Retain player IDs for submission alignment.
2. Apply log transformations to financial values and standardize numeric predictors. The log transform reduces the influence of very large financial values, and standardization gives the optimizer a better-scaled feature matrix.
3. Multiply selected skill features by exact-position indicators. These interactions allow, for example, a goalkeeper attribute to contribute differently for keepers and outfield players.
4. Implement linear regression in NumPy with an unpenalized intercept and optional L1 or L2 penalties. L1 uses soft thresholding. Compare OLS, Lasso, and Ridge on matched data and objectives. Compare plain full-batch gradient descent with FISTA at the same L2 setting and stopping tolerance.

On development folds, the mean prediction scored 6.9856 RMSE, the raw-finance linear baseline scored 1.7052, and its log-finance variant scored 1.4156. Correlation selection and PCA each increased CV RMSE relative to that log-finance baseline. The exact-position model reached 0.6013 CV and 0.5772 holdout RMSE. The three NumPy baselines agreed with their scikit-learn equivalents within 0.001 rating points per holdout prediction.

## Step 2 — Train with masked positions

The exact-position model had 1.4717 RMSE on 123 holdout players with a missing position. For those players, all exact-position skill interactions were zero.

1. Pool mirrored positions into nine families and interact each family with all 34 technical and goalkeeper attributes. Sharing left and right weights gives each family more observations.
2. Within each training partition, add one copy of each player with a recorded position and mask only that copy's position. Keep its observed rating. This teaches the same regression model to score profiles without a position. Leave each validation row in its observed form.
3. Add interactions activated by a missing position, so the model can learn different weights for this case. Scale the normalized NumPy L2 coefficient by the ratio of original training rows to augmented rows. This matches the experiment's penalty in the sum-of-squares convention.

Development CV RMSE fell to 0.4731 and holdout RMSE to 0.4532. Missing-position holdout RMSE fell to 0.9682. The full refit had 25,200 rows after augmentation and exported `regression_submission_position_masked.csv`.

## Step 3 — Add position imputation and residual correction

Masking improved predictions when position was unavailable, but technical attributes still carry information about the likely position. For players with recorded positions, the linear model also left predictable errors.

1. Train a logistic classifier on players with recorded positions, using their 34 technical attributes, height, weight, and age. For a missing position, predict the rating under each plausible position and weight the ratings by the estimated position-family probabilities. This retains uncertainty across plausible positions.
2. Generate out-of-fold linear predictions with three inner folds and seed 124 within the training partition. Fit a histogram gradient-boosted regressor to the observed rating minus that out-of-fold prediction. With cross-fitting, each training residual describes a prediction made on a player excluded from that linear fit.
3. For recorded positions, add 0.70 times the predicted residual to the linear rating. For missing positions, use the probability-weighted position ratings and apply empirical potential bounds. The upper bound is potential plus two. For players aged 30 or older, the lower bound is potential minus two. Development data had two exceptions to the lower bound, so treat it as a calibration heuristic.

Holdout RMSE improved to 0.4038. Recorded-position RMSE fell from 0.4107 to 0.3900 and missing-position RMSE from 0.9682 to 0.6168. The submission used the trained NumPy regressor, an auxiliary position classifier, and an auxiliary residual model. The fitted components passed the save/load prediction check.

## Step 4 — Add profile interactions and rating calibration

The corrected model still had errors associated with player profile and position uncertainty. The target ratings are integers, and the loss favors the estimated mean rating when multiple integer outcomes are plausible.

1. Add age-by-potential interactions, reputation and skill thresholds, potential relative to reactions, and a release-clause-to-market-value feature based on the difference of the two log-transformed amounts. These features allow player attributes to have different effects across ages and rating ranges within a linear model.
2. Train residual correction on out-of-fold predictions for players with recorded positions. Use pooled position as a categorical feature and add age, potential, and financial inputs. The selected tree configuration uses 300 boosting iterations, 12 leaves per tree, learning rate 0.06, and at least 35 training rows per leaf. Apply 0.95 times the predicted residual.
3. Convert the corrected continuous rating into the expected integer rating under a Gaussian calibration with standard deviation 0.26. Sum each nearby integer multiplied by its probability mass. This pulls confident predictions toward an integer while keeping uncertain predictions continuous.
4. Apply residual correction and integer calibration to each plausible position before averaging. Raise the position probabilities to the power 1.25 and renormalize them. Clip the probability-weighted missing-position prediction using the same empirical potential bounds.

Development CV improved to 0.3851. Seed-42 holdout RMSE was 0.3773, with 0.2613 MAE and 0.9971 R². The recorded- and missing-position RMSEs were 0.3665 and 0.5494, respectively. The full refit exported `regression_submission_profile.csv` and reproduced its predictions after reloading the saved pipeline.

## Where error remains

| Original holdout group | Players | RMSE |
|---|---:|---:|
| Players with a recorded position | 2,454 | 0.3665 |
| Players with a missing position | 123 | 0.5494 |
| Goalkeepers with a recorded position | 278 | 0.4129 |
| Forwards with a recorded position | 434 | 0.3989 |
| Midfielders with a recorded position | 934 | 0.3520 |
| Defenders with a recorded position | 808 | 0.3473 |

Players with a missing position have the highest per-player error. Players with recorded positions contribute about **90% of the total squared error** because they make up about 95% of the holdout. With the current recorded-position errors, perfect predictions for missing positions would yield about 0.3577 RMSE on the original holdout. A substantial further gain therefore requires improving predictions for recorded positions. Goalkeepers and forwards are useful groups for a focused check.

## Experiment log

### 30 November 2026 — Missing-position weighting and residual averaging

The profile model averages plausible position ratings using the position classifier alone. The position-masked linear model can also estimate a rating from the player's attributes with the position left missing. Test whether agreement with that estimate improves the probability-weighted rating. Separately, test whether averaging residual corrections from different inner splits reduces fitting variability.

- **Missing-position agreement.** Let `p_f` denote the classifier probability for position family `f`, `r_f` its corrected and calibrated rating, and `m` the missing-position linear rating. Multiply the existing weight `p_f^1.25` by `exp(-λ × (r_f - m)^2)` and renormalize across families. This discounts plausible positions that imply very different ratings from the player's position-masked estimate. Use `λ = 0.16` with one residual model.
- **Residual averaging.** Average three boosted residual models of the same size, trained from out-of-fold predictions with (inner folds, seed) settings (3, 124), (5, 124), and (3, 227). Use the current residual multiplier of 0.95 and rating calibration scale of 0.26. Combine the residual mean with missing-position agreement at `λ = 0.08`.
- **Role specialists.** Blend additional goalkeeper and forward residual models into the pooled correction. Test whether tailoring residual corrections to higher-error roles improves the overall score.

| Local configuration | Development CV RMSE | Holdout seed 42 RMSE | Holdout seed 87 RMSE |
|---|---:|---:|---:|
| Current profile model | 0.3851 | 0.3773 | 0.3801 |
| Missing-position agreement | 0.3835 | 0.3753 | 0.3789 |
| Three residual models plus missing-position agreement | **0.3825** | **0.3750** | **0.3782** |
| Goalkeeper and forward specialists, 25% blend | 0.3854 | 0.3775 | 0.3805 |

The simplest change improved missing-position RMSE from 0.5494 to 0.5202 on seed 42. Averaging the three residual models produced the lowest development CV error and improved both holdouts by roughly 0.002 RMSE. The NumPy implementation reproduced the two reported improvements on the original holdout. The specialist models increased overall error. The two holdouts are alternate splits of the same dataset, and the gains are small enough to treat the new variants as experimental. The Kaggle score of 0.36836 belongs to the submitted profile model.

**Decision.** Keep the comparison in the log. Missing-position agreement is the smallest change to try in a future submission. The three-model version has the strongest local evidence and adds two boosted-model fits. A larger gain depends on reducing error for players with recorded positions.

### 30 November 2026 — Implement missing-position reweighting

The profile regressor scores players with missing positions twice in different ways. First, it estimates a rating from their profile with position left blank. Then it scores each plausible position with residual correction and integer calibration.

Multiply each position family's existing probability weight by `exp(-0.16 × (candidate_rating - masked_rating)^2)` and normalize the resulting weights in log space. The profile-only rating acts as a soft check on the plausible-position estimates. Apply the same empirical potential bounds after the weighted average.

The implementation builds missing-position interactions from numeric model features and excludes categorical columns by name. This keeps the feature schema consistent when an input partition contains only missing positions and its column is inferred as numeric.

The patched NumPy pipeline scored **0.3753 holdout RMSE** compared with **0.3773** for the submitted profile configuration. Missing-position RMSE fell from **0.5494 to 0.5202** across the 123 affected holdout players. Recorded-position holdout RMSE was **0.3665**. The patch also passed an all-missing-position input check. The full-data refit exported 5,522 finite predictions with the ~id,target~ schema and sample ID order.

**Status**. The Kaggle submission `regression_submission_position_reweighted.csv` scored **0.36798 RMSE**, down **0.00038** from 0.36836.

### 30 November 2026 — Evaluate market-value calibration

The profile features already include market value and release clause. The calibration experiment estimates the typical value at each plausible rating so it can distinguish nearby integer ratings. Each valuation model was fitted on the training rows of the corresponding split, using the observed rating as a predictor of log price. During validation, the valuation models received candidate ratings generated from the pipeline prediction. The held-out ratings were used to compute RMSE.
1. Fit a histogram gradient-boosted regressor with absolute-error loss for log market value, using positive market values. Condition on the rating, age, potential, potential minus rating, a goalkeeper skill indicator, position group, international reputation, and rounded league tier.
2. Score eight integer ratings from three below to four above the floor of the current prediction. Use a Gaussian prior centered on the current prediction with scale 0.42. Weight each candidate by a Student-t residual score with three degrees of freedom and log-market-value scale 0.08. Normalize the resulting weights and predict their weighted mean rating.
3. Test a second valuation model for log release clause with scale 0.20 and log-weight multiplier 0.25. For each variant, keep the current prediction when none of its valuation inputs are positive and finite.

| Local configuration | Development CV RMSE | Holdout seed 42 RMSE | Holdout seed 87 RMSE |
|---|---:|---:|---:|
| Current reweighted pipeline | 0.3835 | 0.3753 | 0.3789 |
| Market-value calibration | 0.3298 | 0.3200 | 0.3221 |
| Market-value and release-clause calibration agreement | **0.3295** | **0.3199** | **0.3220** |

The CV comparison and market-only holdouts use the objective-matched Ridge proxy. The two-valuation holdout scores were verified with the NumPy rating pipeline. On seed 42, recorded-position RMSE fell from 0.3665 to 0.3114 and missing-position RMSE fell from 0.5202 to 0.4578 with both valuation inputs. The same calibration improved all four main position groups and all four observed league tiers on both holdouts. Gains concentrated in rows with a positive market value. The release-clause term reduced CV RMSE by 0.00025 compared with the market-only variant.

**Decision**. Advance the market-only variant to the next implementation experiment. One valuation model delivers almost the entire gain. These scores are local, and the current reported Kaggle RMSE is 0.36798.

### 30 November 2026 — Implement market-value calibration

Section 7 fits one auxiliary valuation model on rows with a positive, finite nilai_pasar. The model minimizes absolute error on log market value with 300 boosting iterations, 20 leaves per tree, a learning rate of 0.07, a minimum of 24 rows per leaf, and L2 regularization of 0.5. Early stopping is disabled so the full-data refit uses the same iteration count as the holdouts.

At inference, the NumPy rating pipeline supplies the center of the eight candidate ratings. The valuation model updates the candidate weights using the observed market value. Players without a usable market value keep their profile prediction. The holdout comparison displays both prediction variants, and the error analysis uses the calibrated prediction.

| NumPy Pipeline | Holdout seed 42 RMSE | Holdout seed 42 MAE | Holdout seed 87 RMSE |
|---|---:|---:|---:|
| Profile with position reweighting | 0.37528 | 0.26036 | 0.37895 |
| Profile with market-value calibration | **0.32001** | **0.18500** | **0.32207** |

On seed 42, recorded-position RMSE fell from 0.36651 to 0.31138 and missing-position RMSE fell from 0.52020 to 0.45945. Predictions matched exactly for the 346 holdout players without a positive market value. Verification ran locally with scikit-learn 1.8.0. The repository pins version 1.7.2.

The full-data refit saved the pipeline as `regression_rating_market_calibrated.joblib` and passed the reload prediction check across both position cases. The export contained 5,522 finite predictions with the `id,target` header, unique IDs, and the sample submission order.

**Status**. The submitted `regression_submission_market_calibrated.csv` scored **0.31180** Kaggle RMSE, down **0.05618** from 0.36798.

### 2 Desember 2026 — Diagnose remaining rating errors

The notebook at 3497b93 reproduced 0.32001 RMSE on seed 42 and 0.32207 on seed 87. Both evaluations refitted the current NumPy-based pipeline on their respective training partitions. The comparison used scikit-learn 1.8.0.

| Holdout group | Players, seed 42 | RMSE, seed 42 | Share of squared error, seed 42 | Share of squared error, seed 87 |
|---|---:|---:|---:|---:|
| Recorded position and positive market value | 2,119 | 0.2934 | 69.1% | 66.4% |
| Recorded position and unavailable market value | 335 | 0.4071 | 21.0% | 23.5% |
| Missing position and positive market value | 112 | 0.4394 | 8.2% | 9.6% |
| Missing position and unavailable market value | 11 | 0.6281 | 1.6% | 0.5% |

Absolute errors above 0.5 rating points accounted for approximately 80% of squared error on both splits. The recorded-position group with a positive market value contributes the most error overall because it covers most players. In the competition test set, 4,680 rows have a positive market value, 753 have only a usable release clause, and 89 have neither.

An exploratory fixed-setting check reused the fitted market value model. Reducing MARKET_LOG_VALUE_SCALE from 0.08 to 0.06 produced RMSE of 0.31777 and 0.31941. Changing only MARKET_RATING_SCALE from 0.42 to 0.46 produced 0.31966 and 0.32115. A release-clause calibration applied only to rows without a usable market value produced 0.31962 and 0.32175 at weight 0.75. Holdout outcomes inform which settings deserve a development-fold trial.

Decision. Prioritize a small cross-validated sweep of the two market calibration scales. Then check whether making the log-value scale depend on out-of-fold valuation error by player group improves on the tuned global scales. Record RMSE and squared-error contributions by market-value availability, position, and league tier. The 0.31180 result belongs to the previous market-value submission.

### Compare calibration tuning with local and learned market evidence

The experiment started from 3497b93 and used the five stratified development folds. Each fold refit the NumPy rating pipeline and its auxiliary models from that fold's training rows. The development folds selected the configurations. Seeds 42 and 87 checked the selected settings with separate holdout fits.

| Configuration | Five-fold development RMSE | Holdout 42 RMSE | Holdout 87 RMSE |
|---|---:|---:|---:|
| Submitted market-value calibration | 0.32977 | 0.32001 | 0.32207 |
| Tuned global scales | 0.32638 | 0.31736 | 0.31953 |
| Age- and goalkeeper-specific valuation scales | 0.32086 | 0.31228 | 0.31505 |
| Empirical potential-gap weighting | 0.32495 | 0.31509 | 0.31721 |
| Direct market-to-rating blend | 0.33145 | 0.32067 | 0.32377 |
| Local market density | 0.30933 | 0.30246 | 0.30271 |
| Learned candidate matching | 0.30790 | 0.29815 | 0.30484 |
| Equal-weight blend of local density and candidate matching | **0.30357** | **0.29498** | **0.29834** |

The best global scales were 0.38 for the initial rating and 0.055 for the log market-value error. Group-based scales used out-of-fold log-price residuals by age band and goalkeeper status, shrunk toward the overall median. Potential-gap weighting estimated how likely the difference between potential and rating was at a player's age.

Both selected predictors reuse the current initial prediction, its eight candidate ratings, and its rating scale of 0.42. The local method looks up training players whose actual rating matches each candidate. It weights those players by similarity in age, potential, goalkeeper status, reputation, role, and league tier. It applies a Student-t kernel to the difference between each neighbor's log market value and the observed log value. The selected age, potential, and log-value bandwidths were 0.7, 1.4, and 0.02. The HGB valuation score uses log-value scale 0.06 and serves as a fallback when the weighted neighborhood has insufficient support. Where support is adequate, the local method gives both log scores equal weight. [Hyndman, Bashtannyk, and Grunwald (1996), Estimating and Visualizing Conditional Densities](https://doi.org/10.1080/10618600.1996.10474715).

The matcher is a histogram gradient-boosted classifier. It learns from each training player's true rating and the six neighboring alternatives within three points. Its inputs include the candidate profile features, the observed log price, and signed and absolute price errors. Three inner folds generate these price errors using valuation fits that excluded the corresponding players. At inference, each method normalizes its candidate weights and yields a weighted mean rating. The blend averages those two ratings. Rows without a positive, finite market value use their profile prediction. [scikit-learn 1.7.2, HistGradientBoostingClassifier](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).

**Status**. The market-evidence blend scored **0.28564** Kaggle RMSE (reported 2 December 2026), down **0.02616** (8.39%) from the previous market-value calibration score of 0.31180.

### Restore the single-regressor export and add technical-skill features

The export fix routes submissions through one NumPy profile regressor.
The profile model improved seed-42 holdout RMSE from 0.453202 to 0.439335.

The richer and compact technical configurations add piecewise-linear age
and potential splines, technical-skill interactions, and a Gaussian
similarity map with 420 training-player anchors. Scaling and anchor
selection occur within each training partition. Original rows have weight
1.0 and position-masked copies have weight 0.10. Both models use accelerated
batch gradient descent with L2 regularization.

| Configuration | Five-fold development RMSE | Seed-42 holdout RMSE | Seed-319 audit RMSE |
|---|---:|---:|---:|
| Profile NumPy | — | 0.439335 | 0.459206 |
| Technical NumPy | 0.447491 | 0.408516 | 0.429717 |
| Compact technical NumPy | 0.431349 | 0.412027 | 0.428500 |

The compact model led on development CV and the seed-319 audit. The richer
model led on seed 42 and had lower audit error for players with missing
positions. Both are retained as submission candidates. The three provisional
refits passed the model reload check and produced distinct CSVs with 5,522
finite predictions in sample ID order. Kaggle scores for these variants
are pending.

[Williams and Seeger, Using the Nyström Method to Speed Up Kernel Machines](https://proceedings.neurips.cc/paper/2000/file/19de10adbaa1b2ee13f77f679fa1483a-Paper.pdf)

### Add market-value interactions and age-based rating bounds

Extended the compact NumPy regressor with market-value interactions and
clipped predictions using rating-minus-potential ranges fitted on training
players by age. Five-fold development RMSE was 0.42382. Local holdout RMSE
was 0.39816 on seed 42 and 0.42092 on seed 319. The full-data refit passed
save/reload and exported 5,522 finite predictions in sample ID order.
Kaggle RMSE is pending.

### Fill missing positions with logistic regression

The market model improved Kaggle RMSE from 0.41424 (compact) to 0.40815.
The next candidate uses a scikit-learn logistic classifier to fill missing
positions with the most probable position family. Masked training copies
use out-of-fold predictions, and the rating model retains a missing-position
indicator. The final rating comes from one NumPy linear regressor.

Five-fold development RMSE improved from 0.42762 to 0.40241. Local holdout
RMSE was 0.38693 on seed 42 and 0.38800 on seed 319. The full-data refit
passed save/reload and exported 5,522 finite predictions in sample ID order.
Kaggle RMSE for the position-imputed candidate is pending.

## Scope and References

The development uses IF3070 Materi 11 - Linear Regression & Logistic Regression (2026) from the lecture. The references outside of the lecture is then documented here.

### FISTA as the bonus optimizer
The NumPy implementation in `src/models/linear_regression.py` uses a full-batch gradient step and extrapolates the next evaluation point using the change between successive weight vectors. When L1 is active, a soft-thresholding step implements the L1 proximal operator. The notebook's bonus experiment uses the same L2 objective, feature matrix, and tolerance for both optimizers. In the recorded run, batch gradient descent took 83,204 iterations and 2.481 seconds, while FISTA took 7,151 iterations and 0.357 seconds. Their holdout RMSEs were 1.380101 and 1.380102, respectively. The comparison supports an optimization-speed benefit. [Beck and Teboulle (2009), A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems, SIAM Journal on Imaging Sciences, 2(1), 183–202](https://epubs.siam.org/doi/10.1137/080716542).

### Auxiliary prediction and calibration methods

- **Position masking and multiclass position averaging**. The multiclass logistic classifier is an extension of the lecture's binary model. Training-only masked copies give the rating model examples with unavailable positions. At inference, estimating several plausible position families and averaging their rating predictions preserves position uncertainty. The law of total expectation motivates probability-weighted averaging. Pooling mirrored positions, tempering classifier probabilities, and weighting agreement with the masked estimate are project-specific choices selected through local validation. [scikit-learn 1.7.2, LogisticRegression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html) and [Pishro-Nik, Conditioning and Independence](https://www.probabilitycourse.com/chapter5/5_1_3_conditioning_independence.php).
- **Out-of-fold residual correction**. Three inner folds produce linear predictions on players excluded from the corresponding fit. A histogram gradient-boosted regressor learns actual rating minus that out-of-fold prediction. The submission uses a NumPy linear regressor as its rating anchor, then adds a scaled estimate of its residual. The second-stage training follows the same out-of-fold principle as stacking and can capture nonlinear errors that the linear score leaves. [scikit-learn 1.7.2, StackingRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.StackingRegressor.html) and [scikit-learn 1.7.2, HistGradientBoostingRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).
- **Soft integer calibration**. With a normal distribution centered on the corrected rating, the probability mass of an integer is the CDF difference between its upper and lower half-point boundaries. Averaging the integers with these masses preserves uncertainty close to a rounding boundary. The scale of 0.26 is a project setting. [SciPy, Normal CDF](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ndtr.html).
- **Market-value calibration**. An auxiliary histogram gradient-boosted model with absolute-error loss estimates typical log market value conditional on rating and player profile. It learns on labeled training rows with usable values. During inference the rating input is a candidate generated around the profile prediction. For each candidate, a Gaussian-shaped proximity term favors ratings near that prediction and a Student-t-shaped term penalizes the discrepancy between estimated and observed log value. The heavier tails reduce the influence of large price errors. The final rating is the normalized weighted mean of eight candidates. The base pipeline also uses market value, so these weights are an empirical scoring rule. The candidate range, three degrees of freedom, and scales 0.42 and 0.08 are project settings. The seed-42 holdout and Kaggle comparisons document the gain from this step. [scikit-learn 1.7.2, HistGradientBoostingRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) and [SciPy, Student's t density](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html).

## Reproduce and update

1. Run the notebook in the repo from a clean kernel. Check the data shapes, seed, and the NumPy versus scikit-learn agreement tests.
2. Evaluate changes on the same development folds. Fit preprocessing, augmentation, and residual models within their training partitions. Check the overall RMSE and the recorded- and missing-position results on the two holdout splits.
3. For a selected configuration, refit on all 12,883 labeled rows. Check reload predictions for both position cases and export exactly 5,522 finite predictions as `id,target` in sample ID order.
4. Add an entry here for each experiment with the change, rationale, settings, evaluation results, and decision. Append the Kaggle score when it is available. Keep earlier entries so their comparisons stay traceable.
