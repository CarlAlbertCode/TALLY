# Results

One subdirectory per experiment. File names encode the model: `PB-<task>-<arm>-lr<lr>-s<seed>` (word problem),
`DIST-<task>-<arm>-s<seed>` (with distractors), `PROD-<task>-<arm>-s<seed>` (direct products). Evaluations of a model
carry its name with a prefix: `CERT`/`AXIS` (certificate), `PERM`/`PERMAXIS` (frame execution), `REGEN` (codebook and
regenerative scan), `PLAIN` (unaltered model at long lengths), `EXACT` (exact layer), `READ` (prototype readout),
`PROOF` (proof at every length).

Common run name fields are `gdp` (gated DeltaProduct), `nh4` (four Householder updates per token), `sc` (prototype state loss), `ssc`
(prediction based prototype targets), `qs` (quiet start), `lr` (learning rate), `s` (seed), `d` (model width), `w`
(wide model) and `l` (layer count). The `pushback/` name is retained because it is part of the recorded run provenance;
it contains the core architecture comparison in Table 1.

| directory | paper |
| --- | --- |
| `pushback/` | Table 1: every arm, task and seed, with the 20 transport checkpoints |
| `checkpoints/` | 28 additional core checkpoints; `proof/CHECKPOINT_MANIFEST.tsv` lists all 48 included checkpoints |
| `regenerative/`, `regeneration-controls/`, `regeneration-sensitivity/`, `representation/` | codebook certificate and regenerative scan and its controls |
| `black_box_comparison/` | registered multiclass WL* style comparison, including frozen, R1 and R2 outcomes; paired inputs are the root `SCALE-*.json` files and `../checkpoints/` |
| `permframe/`, `exact/`, `scale/` | frame certificate, frame execution, the exact layer, A8 and S8 |
| `distractor/`, `generality/`, `quiet-start/` | distractors and direct products without state collapse |
| `state-collapse/`, `state-collapse-confirmation/`, `language-and-seeds/`, `privileged-supervision/` | state collapse, its matched control and the language modelling check |
| `proof/` | the proof at every length (`PROOF_LIST.tsv` lists the models) |
| `self-supervised-gated/` | prediction based prototype targets (confidence gate and late start); the historical name refers only to auxiliary grouping, while task training remains supervised |
| `natural-text-and-scale/` | state collapse among WikiText-2 bytes, and at width 256 with 4 layers |
| `forgetting/` | transports that reset or flip flop, certified as finite monoids and proved (Section 8) |
| `forgetting-limits/` | what a forgetting transport does not learn: partial resets and an arbitrary automaton (33 runs, none certified) |
| `language-diagnosis/` | what the transport does inside the WikiText-2 models (used lightly, no structure) |
| `exact-from-scratch/` | the exact layer trained from scratch, without and with state collapse (deterministic) |
| `iclr_figures/` | figures from the original experiments |

The [experiment guide](../docs/experiments.md) gives commands for rebuilding the main tables and checking the released machines. [Later studies](../studies/) and the [December preprint evidence](../paper/anc/) have separate records.

The logs include an unsupported baseline monoid extraction, a scale run that exhausted GPU memory and four rejected controls. The [current verification directory](../verification/) contains the exported integer machines.
