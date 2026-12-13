# Follow-up protocol

Recorded before follow-up outcomes on 6 November 2026. The first revision is retained separately with hashes. These studies address unresolved scientific questions; neither is assumed to improve the paper.

## Published active extraction

Use the actual AALpy 2.0.0 L* learner and StatePrefixEqOracle, following the published coverage-guided RNN extraction approach of Muskardin, Aichernig, Pill and Tappler (2022). This is the released library with an adapter for the TALLY network, not a claim to reproduce the original RNN training experiments or the Weiss abstraction oracle. Learn a Mealy machine because TALLY emits one class after each token and has no observed empty-word output.

Cohort: the same nine submitted comparison checkpoints, A5/A6/A7 seeds 12301-12303. Start with A5/12301 to validate feasibility, then retain all cases, including timeouts. The oracle uses 25 walks per state and walk length 12, the library defaults, and fixed random seed 2026110701. Allow at most ten learning rounds, 300 seconds per case after fixed naming/selection queries and warmup, 2,000,000 logical input positions and 8,192 hypothesis states. These caps do not imply convergence or inability to recover with more resources. Record every complete hypothesis before its equivalence test, all returned counterexamples, query budgets and termination reason. The library counterexample processing remains enabled. The network adapter may prefetch short extensions for batching; count these additional observations and physical padded positions separately. Validate its output against ordinary model evaluation before the pilot.

Freeze every structure and outcome of learning before task scoring. Reuse the first revision's 2,048 naming words and 256 selection words, relative teacher-agreement selection, and independent reachable-pair task checker. Name readouts from predictions before selection, then separately from the same short task labels after freezing. Also report the last active hypothesis and its native edge outputs, so common readout construction cannot hide a poor original extraction. Do not select a learning round using task correctness. Compare this row with the retained geometry, passive clustering, completed clustering and tolerant-output results; no unequal query budget or access condition is presented as matched computational cost.

## Predicting errors on repeated relations

Question: does the direction of a short loop's execution defect relative to readout margins predict its first wrong endpoint more usefully than defect magnitude alone?

Cohort: the same six frozen A5/S5 checkpoints, seeds 12311-12313. Use the recovered finite action and aligned exact orbit/readout already used in the intervention. Enumerate nonempty first-return words of length at most eight using nonidentity tokens, using only the recovered transition table. Retain all if at most 128; otherwise retain the 128 smallest SHA256 word hashes. Exclude the previously inspected relation [1,1,1] from the primary set and retain it as an explicitly previously observed control. No measured failure determines word selection.

For each word w, let F be its learned continuous operator product, s the fixed start, v=(F-I)s, and c_j the fixed readout prototypes (c_0=s). Before simulating repeated copies, save the first-order endpoint prediction min_j ||c_j-s||^2 / (2 (c_j-s)^T v) over positive denominators. Also save the magnitude-only proxy m/||v||, where m is half the nearest prototype separation at the start. Neither proxy is fitted to observed errors. The former includes direction and decoder margins; the latter is a distance scale, not a certified failure time.

A finite-power identity gives F^n s = s+n v + sum_{j=0}^{n-2}(n-1-j) F^j (F-I)^2 s. Use the norm bound from this identity to bracket nearest-prototype margins, retaining the actual norm of F rather than assuming exact orthogonality of stored operators. Check the identity and margins on independent small matrices before running checkpoints. Numerical bounds are not interval-arithmetic certificates.

Measure the first incorrect nearest-orbit output at complete-word endpoints for n=1,...,4096 copies. Censor beyond that cap. Compare factor-two coverage, log error and within-checkpoint ranking for the fixed directional prediction and the magnitude proxy. Report censoring and all selected relations. Do not call endpoint failure an exact first error over every intermediate input position, do not infer uniform-random failure horizons, and do not claim a universal inverse-square law. Repeat exact discrete execution as the positive control; its endpoint must remain the initial state. Persist predictions and their hashes before measuring outcomes. No model is retrained.

## Integration rule

Integrate results only if they resolve a reviewer question, expose a mechanism or tighten a claim. Retain failed hypotheses and limits. Keep the ten-page main limit and avoid expanding the central claim beyond finite computations recovered in the tested models. The author reviews responses; no external posting is authorised by this study.
