# Follow-up amendments

After the six first-order relation tests, before second-order predictions or their held-out evaluation: the direction-aware predictor improves median log error in all six checkpoints, but the S5 relation [3,3] gives a clear first-order failure (for seed 12312, predicted 11767.2 repetitions versus 151 observed). This motivates testing the curvature term, not changing the original predictor or hiding its errors.

Use the second-order finite-power approximation s+n(F-I)s+binom(n,2)(F-I)^2s, with the same fixed prototypes and relation selection. Predict the first integer endpoint whose approximate nearest-prototype margin is negative, at most 4096 repetitions. Bound the omitted term using sum_j binom(n-1-j,2) F^j (F-I)^3s. No coefficients or thresholds are fitted.

Primary new evaluation: the four existing A5/S5 checkpoints with seeds 12314 and 12315, whose relation-error outcomes have not been examined. Recompute the original first-order predictor and magnitude proxy on these same cases. Save predictions before measuring outcomes. Report every selected relation, all failures and censoring. The six earlier checkpoints are development data; any second-order diagnostics on them are labelled retrospective, not held-out confirmation. Relations within a checkpoint are correlated and are not independent trained models.

AALpy native hypotheses are stored separately from later shared-readout files, preserving their original hashes and counterexample history. This packaging clarification precedes active-extraction outcomes.
