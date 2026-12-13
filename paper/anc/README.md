# Additional evidence for TALLY

The files here accompany Section 9, Figure 3 and Appendices M to Q of the extended preprint. They contain selected case records and exported finite machines from the follow-up studies. The main TALLY training and verification package remains separate.

## Check the results

Unzip the files together and run `python3 verify.py` with Python 3.9 or newer. The checks use only the standard library. Run with assertions enabled. A mismatch stops the script. To recreate Figure 3 as `history.pdf`, run `python3 plot_history.py` with NumPy and Matplotlib installed. The manuscript source already includes the figure.

The script recomputes the main counts from saved outcomes. For the exported reset and register machines it traverses the reachable pairs of states and checks outputs against the task. It does not train networks, run inference, repeat the optimisation or reproduce every diagnostic in the appendices.

## Where to look

- **First errors, Appendix M and Table 13.** `prediction.csv` pairs the predicted and observed first errors. `scales.csv` varies the size and sign of the defect. `controls.csv` holds the mixed signs and GRU cases. `contrasts.csv` compares sign choices selected by each forecast. `random_signs.csv` uses the transport alone. `search.csv` records query costs and `loop_predictions.json` includes the repeated words. First error positions begin at 1. A blank observation means no error was recorded within the query. A missing forecast counts as a miss when a neural error was observed. The random sign ratios cap the horizon at 16,384 tokens.
- **Continuous repair, Appendix N and Table 14.** `first_attempt.json` and `initial_repair.csv` concern development and the earlier seven models. `repair.csv` compares four arms on eleven checkpoints. Match rows by model and stream index. The arms are the unmodified network (`original`), the bounded solver (`repair`), and ordinary minimisation of the state or matrix residual (`state` and `matrix`). Count a stream as correct only when every neural answer is right. Do not pool the two experiments or treat the streams seen by different seeds as independent.
- **History, Figure 3 and Table 15.** `history.csv` gives the expected class and the predicted class in each condition. The fixed grid is named `coarse`. The stress sample favours particular patterns on biased inputs. The last two columns start after the first 80 identities and describe alternative extensions of that same prefix. A match at the endpoint says nothing about intervening outputs. `memory_swap.json` records correctness at 128 successive positions for four donor combinations. `gru_history.json` holds a separate transfer check on the existing GRU.
- **Partial reset, Appendix P and Table 16.** `reset_development.json` and `reset.json` separate development and the two fresh seeds. `products.json` contains combinations of graphs. `nfsm.json` supplies the anchored discrete control. The reference state encodes twice the counter plus the bit. The three tokens advance the counter, toggle the bit and clear the bit.
- **Coupled registers, Appendix Q.** `registers.json` contains the frozen candidates, including failures. Token 0 flips the first bit, token 1 adds the second bit to the first modulo two and token 2 cyclically shifts the bits. The two tasks report the first bit or equality with the initial state. A weighted automaton uses a linear readout over the field with two elements.

The checksums cover every file in this archive except the checksum list itself. On systems with GNU coreutils, run `sha256sum -c SHA256SUMS` in this directory.
