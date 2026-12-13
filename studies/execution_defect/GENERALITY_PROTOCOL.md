# Bounded generality experiment

Registered before training, 2026-09-22. Two runs, one fixed seed 23401, no hyperparameter search.

Use the existing LanguageModel with two layers, width 64, an eight dimensional TALLY transport, and the existing GRUMixer (hidden size 64) replacing gated DeltaProduct. No prototype auxiliary loss. Train 20,000 words of length 128 for two epochs, AdamW learning rate 0.001, batch 64. Select the checkpoint by minimum validation loss at length 128, evaluated every 100 steps and at the end, on 1,024 independent words. No long-length selection or training extension.

Arm C uses canonical A5 generators and labels. Arm R uses an independently sampled order-2 double transposition and order-3 cycle that jointly generate A5, plus a random permutation of the 60 output labels, with presentation RNG seed 20260922. This changes generator orders from the canonical (3,3) pair to (2,3) while keeping alphabet size three and transitions representable by two Householder reflections. Use the same training input tokens and initialization seed in both arms. No oracle labels or task table enter frame extraction; freeze its output before using the table for verification.

Report training fit, extraction success/failure, finite transition and readout verification, transport/prototype accuracy and full neural accuracy at lengths 128, 2048, 8192 and 32768. Use 64 sequences per tested length. Successful runs show portability of the TALLY transport across backbones, not spontaneous equivalent structure in an unmodified GRU. A single paired seed is a controlled demonstration, not an extraction success-rate estimate. Failure is retained and ends this branch without tuning.

Reproducibility: archive exact task tables, label maps, generator permutations, checkpoint/config, random seeds, code hashes and runtime. Reuse the original finite frame extraction algorithm. Task verification follows extraction and is exhaustive over the recovered finite states.

## Factorial amendment, after the original pair

The canonical arm fitted (best validation accuracy 1.0), while the combined randomized arm did not (0.2564 at its best loss). Add exactly two untuned arms, using the same seed, budget and task realizations: canonical generators with the already sampled label permutation, and the already sampled (2,3) generators with canonical labels. This completes a 2x2 control to distinguish output numbering from generating-set difficulty. It is an adaptive diagnostic, not an independently preregistered confirmation. Do not extend training or change hyperparameters after these results.
