# Earlier designs

These files support the “Earlier designs” appendix of the [preprint](../paper/TALLY.pdf). The model names and seeds come from those experiments. `orbit-gdp` denotes the earlier configuration. The main comparison uses `orbit-gdp-nh4`.

| Experiment | Question |
| --- | --- |
| [Long sequences](results/finite-horizon/) | Does an orthogonal update keep the model accurate indefinitely? |
| [Repair](results/repair/) | Can a recovered table correct drift, and does cluster purity predict when that works? |
| [Training constraints](results/crystal-and-consistent/) | What happens when training favours discrete directions or pulls states with the same label together? |
| [Restoration](results/restoration/) | How far can the model run if the state periodically returns to the nearest labelled centre? |

The [earlier layers](code/) are kept here to distinguish them from the [model used in the main experiments](../zoology/mixers/tally_orbit.py). The [table script](../tools/paper_numbers.py) reads these original records.
