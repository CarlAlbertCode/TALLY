# Experiments in TALLY

[Paper](../paper/TALLY.pdf) · [Recorded results](../results/) · [Additional studies](../paper/anc/) · [Back to TALLY](../README.md)

Run the commands below from the repository root. The [additional evidence](../paper/anc/README.md) has its own checker. It uses the Python standard library and runs without a GPU.

```bash
python3 paper/anc/verify.py
```

## Check one extracted machine

The training environment targets Linux, Python 3.10 and CUDA 12.6. The setup script creates `.venv-fla` and installs the local package. The checker uses the task definition in that environment and runs on CPU.

```bash
bash scripts/setup_env.sh
source .venv-fla/bin/activate
python tools/verify_finite_machine.py \
  --certificate verification/core/PROOF-confirmation-PB-a5-orbit-gdp-nh4-lr1e-3-s12311.json \
  --task a5
```

The example has 60 reachable states and three inputs per state. The checker follows all 180 transitions and compares each output with the task. Once every reachable state agrees and every transition preserves that agreement, the check covers sequences of any length.

The [53 core exports](../verification/core/) have a separate [summary](../verification/integer-checks.json). The [checkpoint manifest](../results/proof/CHECKPOINT_MANIFEST.tsv) lists the 48 core weights distributed here. Five larger models have verification records without the original weights. The [nine comparison checkpoints](../checkpoints/) belong to a separate experiment.

## Train one model

```bash
bash scripts/verify.sh
bash scripts/reproduce_one.sh
```

The first command runs the CPU tests. Set `TALLY_VERIFY_GPU=1` to include CUDA tests. The second command needs a CUDA GPU. It trains the model for the example above, extracts its frame and verifies the new machine. Outputs go to `reproduction/a5-seed-12311/` unless you pass a different directory as the first argument.

## Find a result

| Paper | Code and records |
| --- | --- |
| Sections 2 and 3 | [Model configurations](../zoology/experiments/architectures.py), [matched runs](../results/pushback/), [error calculation](../studies/execution_defect/) and [six interventions](../studies/rebuttal/) |
| Sections 4 and 5 | [Codebook](../tools/regenerative_eval.py), [frame search](../tools/permframe.py), [exact layer](../tools/exact_finetune.py) and [state loss](../zoology/mixers/tally_orbit.py) |
| Section 6 | [Original comparison](../results/black_box_comparison/), [common readouts](../studies/rebuttal/) and [active extraction](../studies/followup/) |
| Sections 7 and 8 | [Finite verification](../tools/prove_all_lengths.py), [reset and set machines](../results/forgetting/) and [failed recoveries](../results/forgetting-limits/) |
| Section 9 and Appendices M to Q | [Forecasts, continuous repair, histories, resets and coupled registers](../paper/anc/) |
| Earlier designs | [Ablations and earlier model variants](../history/) |

## Check the study records

With the environment active, the following commands read the saved results.

```bash
python tools/paper_numbers.py --out paper-numbers
python studies/rebuttal/audit_revision.py
python studies/followup/audit_followup.py
python studies/frame_search/verify.py
```

The [product frame study](../studies/frame_search/) reuses three diagnostic models. It names states from the task specification after extraction. These checks are separate from the 53 core machines. The release manifest records both hashes of the report script because the table headings changed after the first hash was recorded.

## Run a larger experiment

The scripts read the recorded settings and seeds. Use `--dry-run` to see the commands before starting a long run.

```bash
python scripts/reproduce.py train rerun --dry-run
python scripts/reproduce.py evaluate rerun --dry-run
python scripts/reproduce.py proof rerun --dry-run
python scripts/reproduce.py lm rerun --dry-run
```

Remove `--dry-run` to run a stage. Train before evaluating, then run the proofs. The language modelling stage is separate. Study reports can overwrite figures and tables in `paper/`. Use a separate checkout for those commands if you want to keep the published source unchanged.

## Build the preprint

The [paper directory](../paper/) contains the source and compiled bibliography from [Zenodo](https://doi.org/10.5281/zenodo.25139424). A TeX Live installation with the packages imported by `main.tex` is needed.

```bash
cd paper
for pass in 1 2 3; do pdflatex -halt-on-error main.tex || break; done
```

The local build writes `main.pdf`. The published PDF is `TALLY.pdf`.
