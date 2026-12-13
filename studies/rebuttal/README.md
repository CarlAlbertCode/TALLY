# Revision experiments

These studies answer the review questions about extraction, execution error and failed recovery. The original submitted results remain unchanged. Five diagnostic checkpoints are fresh reproductions because the original product and partial-reset failure weights were not retained.

## Results

- Operator recovery and tolerant output extraction verify all nine comparison checkpoints with the same short-label readout. Both verify eight with a readout named by model predictions; the ninth has the same incorrect output label.
- Passive state clustering verifies all six A5/A6 checkpoints. On A7, the geometrically initialised candidate lacks one transition in each run. Representative-prefix successor queries fill that entry without changing observed transitions, yielding three verified machines. The experiment does not establish unique recovery capability for operator geometry.
- Defect interventions on six frozen A5/S5 checkpoints consistently order the sampled failure horizons. Five are new replication cases. The exact arms have no observed errors through 32,768 tokens. Two controls confined to the active subspace reproduce the crossings.
- Conditional moments remain accurate for biased iid inputs. Repeated relations initially accumulate coherently and fail much sooner than the uniform random test. State-error prediction is distinct from classification-horizon prediction.
- All three fresh A5 x Z7 models yield verified 420-state codebooks while frame search fails.
- Both fresh partial-reset models fit the short task, but their transport probes remain poor and supervised-centre transition checks fail. This does not prove information is absent under every possible readout.

## Reproduce

From the repository root, use `bash scripts/setup_env.sh` and `.venv-fla/bin/python` for the commands below. The setup includes SciPy and scikit-learn. The CUDA runs were made on an RTX 4070 laptop GPU. `results/environment.json` records versions.

```bash
.venv-fla/bin/python -m pytest tests studies/rebuttal/test_mechanism.py studies/rebuttal/test_matched.py -q
.venv-fla/bin/python studies/rebuttal/audit_revision.py
.venv-fla/bin/python studies/rebuttal/report.py
```

`audit_revision.py` checks frozen selection hashes, every candidate's structures and readouts, the selected exports, and the three fresh product machines with the independent integer checker. It permits redundant states. Missing transitions are represented by an explicit error sink for independent checking; the primary selection protocol separately requires complete tables.

To rerun the experiments:

```bash
.venv-fla/bin/python studies/rebuttal/matched_extraction.py --group a5 --seed 12301
.venv-fla/bin/python studies/rebuttal/mechanism.py
.venv-fla/bin/python studies/rebuttal/active_control.py
.venv-fla/bin/python studies/rebuttal/state_completion.py
```

Repeat the first command for groups `a5,a6,a7` and seeds `12301,12302,12303`. The state completion command is the documented coverage amendment, not the original passive clustering baseline. The state comparator reimplements the clustering and majority-transition recipe of Wang et al. (2018), adapted to multiclass outputs; it is not unpublished author code. The output comparator is the retained tolerant observation-table adaptation, without an equivalence-query loop.

`fresh_reproductions.py` runs the five recorded training configurations and skips existing checkpoints. To repeat training, preserve the included files elsewhere first. `run_diagnostics.py` evaluates newly available checkpoints and skips existing reports. All products use the original codebook radius and rank threshold, without task labels or task order during extraction. Probe and centre results on partial resets are supervised diagnostics, not blind recovery.

`PROTOCOL.md` records the initial choices. `AMENDMENTS.md` records changes and their timing relative to observations. The primary comparison, all rejected candidates, the coverage control and both readouts are retained under `results/`. Integer exports are under `verification/revision/`. Original submitted data remain under their existing paths.

For the released archive, absolute checkout paths in training logs and command records are normalised to `.`. Numerical records, checkpoints, frozen selections and structure hashes are unchanged.
