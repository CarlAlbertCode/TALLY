# Follow-up studies

Two additions test different questions: published active extraction with counterexamples, and a local prediction of readout failure on repeated relations. All runs use existing checkpoints. No new model is trained here.

## Repeated-loop prediction

`relation_prediction.py` tests the first-order rule on six development checkpoints. Its failures motivate the recorded curvature amendment. `curvature_prediction.py` then tests a fixed second-order rule on four withheld checkpoints (A5/S5 seeds 12314 and 12315), retaining five A5 and 128 S5 relations per checkpoint. Relations are selected from the recovered action without observing their errors.

The second-order prediction is within a factor of two for 265/266 checkpoint-relation pairs, with median multiplicative error 1.040. The first-order rule reaches 251/266; the magnitude proxy reaches 182/266. Even a retrospectively optimised constant per checkpoint reaches only 209/266. The relations within a checkpoint are correlated. The result concerns complete-loop endpoints under a fixed nearest-orbit transport readout, not the first wrong intermediate token or the full neural decoder.

Predictions and operator products were saved before observation. `audit_followup.py` independently replays every measured first failure token by token, checks each discrete relation and verifies the quadratic remainder bound at the failure endpoint. The bound is numerical, not an interval certificate. Original first-order failures remain available. The active audit also converts native Mealy outputs to a state-output machine and checks them independently; its task-map diagnostics use ground truth only after selection and never repair a reported readout.

## Active extraction

`active_extraction.py` calls the unmodified AALpy 2.0.0 L* learner and StatePrefixEqOracle. The TALLY adapter exposes only token-output queries; it prefetches short extensions in batches and counts their logical and padded physical positions. Native Mealy hypotheses are retained separately from the common state-readout construction. The published counterexample loop is enabled. This uses the published library with a new network adapter, not the original authors' RNN training experiments or the Weiss abstraction oracle.

The original nine cases use a 2,000,000-position cap. After A6 equivalence sweeps exhausted it, `ACTIVE_BUDGET.md` fixes a 10,000,000-position extension for all six A6/A7 cases, retaining the same 300-second and ten-round caps. Both budgets remain in the archive. A stopped conformance search is not a proof of equivalence to the neural teacher. A separate task check can nevertheless establish correctness of a saved finite hypothesis.

The same short naming/selection words, label-free selection and task checker as the first revision are used. Both prediction-named and task-label readouts are evaluated after structures are frozen. Native Mealy outputs and every returned counterexample are also checked against the task afterward. No outcome under a resource cap establishes that active extraction is intrinsically unable to recover a task.

The extended protocol yields 7/9 verified selected machines with either common naming source and 6/9 with native Mealy outputs. All six A5/A6 sweeps complete; every A7 run reaches the position cap. A post hoc task-map check finds correct transition structure in all nine selected machines. The two task-label failures leave one and 97 states unnamed; prediction naming also makes label errors. Those diagnostic task maps never replace the scored readouts. Four counterexamples are processed, and the teacher is task-wrong on two. In one, the hypothesis is task-correct while the teacher is wrong: teacher fidelity and task correctness are different objectives. `results/active-summary.json` and `independent-checks.json` retain the counts and checks.

## Reproduce

After `bash scripts/setup_env.sh`, run from the repository root:

```bash
.venv-fla/bin/python -m pytest studies/followup -q
.venv-fla/bin/python studies/followup/relation_prediction.py
.venv-fla/bin/python studies/followup/curvature_prediction.py
.venv-fla/bin/python studies/followup/active_extraction.py
.venv-fla/bin/python studies/followup/extend_active.py
.venv-fla/bin/python studies/followup/audit_followup.py
.venv-fla/bin/python studies/followup/report.py
.venv-fla/bin/python studies/followup/report_active.py
```

Active extraction skips completed reports. Preserve or move included results before rerunning those cases. The fixed protocols and their timed amendments are in `PROTOCOL.md`, `AMENDMENTS.md` and `ACTIVE_BUDGET.md`; source and checkpoint hashes accompany the records. `environment-packages.txt` records dependencies. The first-order data are development results; only the four specified checkpoints are held out for the second-order predictor.

Sources: [Learning Finite State Models from Recurrent Neural Networks](https://doi.org/10.1007/978-3-031-07727-2_13), [AALpy](https://doi.org/10.1007/s11334-022-00449-3), [published extraction examples](https://github.com/DES-Lab/Extracting-FSM-From-RNNs).
