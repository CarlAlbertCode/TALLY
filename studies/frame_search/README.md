# Product frame search

The original axis search fails on an exact six dimensional A5 x Z7 action and on three fresh trained reproductions. The codebook route already recovers all 420 task states in these reproductions. This diagnostic adds seeds from the orthogonal complement of the axes already found, without changing the search tolerances or learned token operators.

The saved results cover one exact example, the three raw trained actions, and twelve basis and token order controls. Every extended search yields a 12-axis frame with 420 generated maps. All corresponding integer executors pass 1,680 transition checks and their output checks. The original search fails in each case. The exact A5 and S5 regression cases retain the original successful frame.

This was a post hoc diagnosis of a known failure. The six dimensional subspaces come from the earlier unlabelled codebook analysis. Task names are assigned from the task specification only after the recovered structure is frozen. These are specification-assisted output names, not readouts learned from short naming words or outputs of the unchanged neural decoder. These cases are separate from the original 53-executor cohort. The twelve controls reuse the same three trained models and the exact example.

## Run

From the supplementary package root, using the environment described in the main README:

```bash
python studies/frame_search/verify.py
python studies/frame_search/report.py
python studies/frame_search/reproduce.py --output /tmp/tally-frame-search-rerun
```

The output directory must be empty and outside this study. The verification and reproduction commands run on CPU. The report command rebuilds `paper/generated/tab_frame_diagnostic.tex`. Verification checks recorded hashes, frames, basis changes and integer executors, and rejects a changed transition and output for every case. Reproduction reloads the three existing checkpoints, reconstructs the compressed operators, repeats both searches and all twelve controls, freezes the structures, then constructs and verifies task names. It does not train a model. It also checks exact A5 and S5 actions.

The three checkpoints and codebook subspaces are reused from `studies/rebuttal/results/reproductions/`; no checkpoint is duplicated here. The stored action arrays are checked against the reconstructed operators during reproduction.

## Files

- `records/`: unchanged numerical records for the exact example and three raw trained models; `records/controls/` contains the twelve coordinate/order variants.
- `source/`: the frozen original search function and the exact augmented source used in the diagnostic. The functions use the helper routines in `tools/permframe.py`.
- `summary.json`: a packaging-only selection of the original checked summary, limited to these cases.
- `provenance.json`: hashes and source paths for the copied records, shared inputs and packaging code. Paths under `candidate_studies/` identify the source audit archive; that private archive is not needed to run this package.

The portable runner and verifier were added on 8 November 2026. They do not replace the historical source hashes. The source protocols, their timestamps and hashes are recorded in `provenance.json`. The optional experiments that changed neural operators are outside this bundle.

Validation on 8 November 2026: all sixteen stored executors verified; all 32 deliberate transition/output corruptions were rejected. The complete CPU reproduction recovered and verified all sixteen cases, with identical successful frames for the exact A5/S5 regression controls.
