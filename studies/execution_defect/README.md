# Execution defect study

This study tests whether the recovered computation explains continuous failure. It uses ten existing A5/S5
checkpoints, one controlled operator intervention, and four short GRU training runs. The original 53 model proof
cohort is unchanged. Three additional GRU executors pass finite verification.

## Findings and limits

* Conditional moments predict mean squared transport error with 3.08% mean relative discrepancy across 120
  checkpoint/length cells. This is numerical evaluation of a real arithmetic expectation, not an integer certificate.
* A threshold frozen on two A5 models predicts the first sampled 90% accuracy crossing within a factor of two
  on 7/8 held out models. A constant prediction of 8,192 already achieves 6/8; the incremental predictive gain is small.
* On one calibration model, scaling the operator defect by 0.5, 1 and 2 gives failure horizons 32,768, 8,192
  and 2,048. The start and prototype readout stay fixed. This is a transport intervention, not a full decoder intervention.
* A GRU with the same transport and canonical generators fits, fails continuously at long lengths, and supplies
  a verified 60 state executor. Permuting output labels also succeeds. Changed generators give mixed results;
  one model yields an exact executor despite poor neural fit, and another fails extraction.

`PROTOCOL.md`, `CONTROL_PROTOCOL.md` and `GENERALITY_PROTOCOL.md` record the sequence of registered hypotheses
and the adaptive factorial amendment. All four GRU runs are included, including failed extraction. No long
evaluation was run for the failed extraction arm because there was no extracted executor to compare.

## Rebuild the report and check the evidence

From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python studies/execution_defect/report.py
python -m pytest -q studies/execution_defect tests/test_compare_extraction.py
```

The report regenerates the new paper figure and GRU table, checks three integer machines against their task
tables, and reports the prediction and intervention scores. Tests compare conditional moments with exhaustive
short word enumeration, check bit identical layer 0 operator reconstruction on all ten checkpoints, reject
corrupted machine outputs and start states, and reproduce the frozen calibration threshold.

## Repeat the diagnostics

The recorded runs used Python 3.10, PyTorch 2.2.0 with CUDA 12.1, NumPy 1.26.4, SciPy 1.15.3,
Matplotlib 3.8.3, Pydantic 2.12.5, einops 0.8.2 and transformers 4.57.3, on an RTX 4070 Laptop GPU.
This differs from the original core training environment in `requirements-lock.txt`. These scripts do not
instantiate gated DeltaProduct, so the FLA kernel package is not required. The intervention and GRU scripts
require CUDA; moment propagation also supports CPU. The inherited model loader needs the ordinary repository
Python dependencies. A current environment may yield small numerical differences; the saved records are the
reference measurements, not a claim of bit identical training across library versions.

```bash
python studies/execution_defect/mechanism.py --cohort calibration --out rerun/defect
python studies/execution_defect/calibrate.py rerun/defect
python studies/execution_defect/mechanism.py --cohort heldout --out rerun/defect
python studies/execution_defect/intervene.py --out rerun/defect/intervention.json

python studies/execution_defect/generality.py --out rerun/gru
python studies/execution_defect/generality.py --amendment --out rerun/gru
python studies/execution_defect/evaluate_generality.py --out rerun/gru
```

Use a fresh output directory. Training refuses to overwrite checkpoints, and calibration refuses to overwrite
the frozen threshold. Each GRU arm uses 20,000 words of length 128, two epochs (626 steps), batch 64, AdamW
at constant learning rate 0.001 with its default weight decay 0.01, gradient clipping at one, and no auxiliary loss.
Validation loss alone selects the checkpoint. The saved outer configuration came from a core model template;
the training loop and logs, not inherited schedule fields, specify these control runs.

Certificates are frozen and hashed before task tables are read for verification. Discovery uses only the
checkpoint, token alphabet and unlabelled words. Short labelled words assign the readout after discovery;
all transitions and outputs are then checked against the known task. This is blind structural extraction,
not discovery of task semantics without supervision.

`source_provenance.json` relates recorded source hashes to packaged sources. Packaging makes the source root
relative and adds output directory arguments. The first two GRU runs predate the factorial amendment and
therefore have an earlier training runner hash; their training loop and budget were retained for the added arms.
Recorded result hashes are preserved. The package does not claim that an earlier execution used the later CLI.
