<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="TALLY — Learned Approximately, Proved Exactly">
</p>

<p align="center">
  <a href="paper/TALLY.pdf"><b>Read the paper</b></a> &nbsp; · &nbsp;
  <a href="https://doi.org/10.5281/zenodo.25139424">Zenodo</a> &nbsp; · &nbsp;
  <a href="docs/experiments.md">Experiment guide</a> &nbsp; · &nbsp;
  <a href="https://github.com/CarlAlbertCode/TALLY/releases/tag/v1.0.0">Release v1.0.0</a> &nbsp; · &nbsp;
  <a href="#citation">Cite</a>
</p>

# TALLY: Learned Approximately, Proved Exactly

A recurrent network can learn to track a state on short sequences and still lose track as small update errors accumulate. TALLY studies length generalization on finite group word problems. It recovers a finite group action from the learned transitions and verifies the compiled finite-state machine and its readout against the task.

Take five objects and rotate three of them, one place at a time. Every third move puts them back where they started. In one trained network, reading the tracking state gives the right answer after 192 moves and the wrong answer after 384. **Can we still recover the right rule from the weights?**

In this case, yes. TALLY adds an eight dimensional state to [gated DeltaProduct](https://github.com/automl/DeltaProduct). Each input moves the state by an orthogonal transformation. A small error in the angle can accumulate even though the length of the vector stays the same.

Multiplying the learned transformations along unlabelled sequences reveals clusters. Each cluster gives a candidate state. Following one more input from each state gives a transition table. Once the table is frozen, a checker compares the starting state, transitions and outputs with the rules of the task.

## What the experiments show

| Question | Result |
| --- | --- |
| How far does the network generalise? | At 2,048 tokens, 16 times the training length, pooled median accuracy on the last 64 positions rose from **1.4% to 98.9%** across 20 matched runs. Accuracy still fell on longer sequences. |
| Can we predict the drift? | Across 120 checkpoint and length pairs, the mean relative discrepancy between predicted and measured mean squared state error was **3.1%**. Predicting the first wrong answer is harder. |
| Does changing the error change when accuracy falls? | On six frozen models, increasing the error brought the first observed drop below 90% forward. Reducing it delayed the drop or kept accuracy above the threshold through the last test. |
| What can we prove? | **53 extracted machines and their readouts** passed the finite checks for every input at every length. The original neural decoder can still make mistakes. |

The [December preprint](paper/TALLY.pdf) also asks what happens if the decoder stays fixed. After fitting the continuous updates to the recovered transitions, **487 of 528** streams of 16,384 tokens were entirely correct, up from 10. On the remaining 41 streams the tracking state gave the right answer throughout. The decoder still distinguished paths that led to the same arrangement.

## Start here

The additional studies include a small checker that runs with Python 3.9 or later and the standard library.

```bash
git clone --branch v1.0.0 https://github.com/CarlAlbertCode/TALLY.git
cd TALLY
python3 paper/anc/verify.py
```

It checks saved forecasts, complete streams, decoder histories, partial resets and coupled registers. To train one model on a CUDA GPU, extract its transitions and check the result, run

```bash
bash scripts/setup_env.sh
bash scripts/reproduce_one.sh
```

The [v1.0.0 release](https://github.com/CarlAlbertCode/TALLY/releases/tag/v1.0.0) also provides the complete ZIP and SHA-256 checksums. The smaller [Zenodo source ZIP](https://doi.org/10.5281/zenodo.25139424) contains the paper sources and additional evidence. From its extracted root, run `python3 anc/verify.py`.

The [experiment guide](docs/experiments.md) lists the commands for checking an existing machine, running the tests and rebuilding the tables.

## Where to look

| Start with | What you will find |
| --- | --- |
| [Model](zoology/mixers/tally_orbit.py) · [Exact layer](zoology/mixers/tally_exact.py) | The tracking state, its training loss and the discrete updates |
| [Recovery](tools/regenerative_eval.py) · [Finite checker](tools/verify_finite_machine.py) | How the transitions are recovered and how the task checks them |
| [Machine exports](verification/) · [Results](results/) · [Weights](results/proof/CHECKPOINT_MANIFEST.tsv) | All 53 core exports, 48 corresponding checkpoints and the original experiment records |
| [Extraction comparison](studies/rebuttal/) · [Active learning](studies/followup/) | Matched readouts, the [nine comparison checkpoints](checkpoints/) and cases where other methods also recover correct machines |
| [Drift](studies/execution_defect/) · [Frame search](studies/frame_search/) | Error predictions, interventions and a diagnosis of failed recovery |
| [Preprint source](paper/) · [Additional evidence](paper/anc/) | LaTeX, figures, bibliography and the records for Section 9 and Appendices M to Q |

## Citation

Carlo Alberto Cacopardo. *TALLY: Learned Approximately, Proved Exactly*. Zenodo, 13 December 2026. Cite [10.5281/zenodo.25139424](https://doi.org/10.5281/zenodo.25139424) for the exact preprint linked to v1.0.0 or [10.5281/zenodo.25139423](https://doi.org/10.5281/zenodo.25139423) for the work across versions.

```bibtex
@misc{cacopardo2026tally,
  author    = {Cacopardo, Carlo Alberto},
  title     = {{TALLY}: Learned Approximately, Proved Exactly},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25139424},
  url       = {https://doi.org/10.5281/zenodo.25139424}
}
```

The code uses the [Apache 2.0 licence](LICENSE). The [Zenodo preprint and its source archive](https://doi.org/10.5281/zenodo.25139424) use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The training code builds on [Zoology](https://github.com/HazyResearch/zoology) and [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention). See [NOTICE](NOTICE).
