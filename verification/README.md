# Verification artifacts

The core checker was rerun without rounding state coordinates: 53 accepted models and four rejected controls.
Accepted reports include integer token tables and readout labels, bound to checkpoint and certificate hashes.
`integer-checks.json` records a second check of those tables using `tools/verify_finite_machine.py`.
`monoid-checks.json` records independent integer checks of 34 accepted reset and set machines in the original results.

No training results were replaced. Numerical extraction and prototype selection remain separate from verification
of the exported integer executor. The known task transition table is the specification in every check.
