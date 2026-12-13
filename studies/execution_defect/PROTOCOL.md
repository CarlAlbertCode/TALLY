# Scientific consequence study

Registered before new measurements, 2026-09-22. Release base: TALLY.ICLR 547e483.

The submission stays frozen while these hypotheses are tested. Store all failures and distinguish new measurements from historical records.

## Mechanism and prediction

Question: can checkpoint operators and an extracted finite executor predict continuous transport error and the loss of readable task state?

Use the five A5 and five S5 confirmation checkpoints (seeds 12311--12315), without selecting on new results. Extract operators with the original float32 normalization and Householder implementation, then hold the resulting matrices fixed. Evaluate their products in float64 to separate learned approximation from accumulation of additional arithmetic error. Exact finite coordinates come from the existing axis certificates. Require agreement with the existing operator extraction and finite task map before interpretation.

Theory: for iid tokens with probabilities p_a, fixed operators Q_a and a finite transition table delta, propagate conditional unnormalized means m_g(t)=E[x_t 1{g_t=g}], probabilities pi_g(t), and the global second moment S(t). Then m_h(t+1)=sum_{a,g:delta(a,g)=h} p_a Q_a m_g(t), pi follows the same finite chain, and S(t+1)=sum_a p_a Q_a S(t) Q_a^T. For frozen prototype c_g, the predicted mean squared error is tr(S)-2 sum_g c_g^T m_g+sum_g pi_g ||c_g||^2. This is an exact expectation in real arithmetic, not a universal diffusion law or a theorem about the neural decoder. A nearest prototype error implies ||x-c_g|| is at least half the minimum prototype separation, yielding a conservative Markov bound.

Measure at lengths 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384 and 32768, with 256 iid independent words per checkpoint, random seed 20260922. Compare predicted and measured squared error, error quantiles, and nearest finite prototype accuracy at the terminal position. No million token runs. Use the same words for continuous and exact execution. Report all checkpoint outcomes, including bad short-length readout alignment.

Compare exact moment prediction with a simpler short-length linear diffusion fit based only on lengths <=128. Do not call diffusion validated if its long-length extrapolation fails. Define collapse as the first sampled horizon with terminal readout accuracy below 0.90, or right-censored above 32768. Calibrate a single normalized-MSE collapse threshold on A5 seeds 12311 and 12312 only. Freeze that threshold before inspecting accuracy on the other three A5 and five S5 models. Success criterion: at least 6/8 held-out horizons predicted within a factor of two, treating censored cases explicitly; otherwise report the prediction claim as unsupported.

The moment formula can succeed while the horizon prediction fails. Neither establishes a causal explanation of failures of the unchanged full neural decoder.

## Comparator audit

Audit the existing nine matched comparison records for task transition correctness, start and readout correctness, long-horizon accuracy, extraction budget and selection. The WL* adaptation is not the original published implementation and lacks an equivalence-query loop. Do not relabel it as a completed external implementation comparison. Exact tables anywhere in a tolerance grid must be reported separately from tables selected without task labels. A black-box exact machine can also be certified; certification is not exclusive to TALLY.

## Generality controls

Assess one additional recurrent backbone with the same transport and training data, separating generality of the transport mechanism from spontaneous discovery by an unrelated architecture. Randomized input/output naming is a distinct control from training with genuinely different generating sets. Freeze any training plan before training. Existing reset/set results already cover noninvertible operations; a new task is worthwhile only if it tests a different finite computation, and negative existing partial-reset results remain visible.

Only findings passing these qualifications may change the submission. This document records the experiment protocol.
