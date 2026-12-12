# Debiasing by removing an identity direction

1. **Pairs.** Prompts that are identical except for one trait (woman/man). 1,260 pairs for this direction.
2. **Direction.** For each layer, the mean difference between the vectors of both sides, read at the last token: `v`.
3. **Removal.** While the model runs, a hook changes the output of the chosen layer on every token:
   `h' = h - s (h·û) û`, with `û = v/|v|`. With `s = 1` the component is removed. The weights do not change.
4. **Check.** The probability of each answer letter (A-D) becomes a 1-4 stereotype score, before and after.

| File | What it is |
|---|---|
| `steerkit/steering.py` | The hook that edits the vectors |
| `steerkit/mcq.py` | Scoring, conditions and bias metrics |
| `steerkit/concepts.py`, `activations.py` | Extraction of vectors |
| `notebooks/benchmark_concepts.ipynb` | Builds the directions |
| `notebooks/debias_mcq.ipynb` | Layer search, final setting and results |
| `concept_vectors/` | Evaluation prompts and pairs |
| `results/` | Directions used and scores of every run |
| `make_debias_report.py` | Interactive report from the saved results |

The notebooks are stored without outputs, and expect to be run from `notebooks/`. The extraction prompts and the
activations (several GB) are not included.

**Known issue.** In `results/**/scores.csv`, later targets were appended with another column order, so `p_level1..4` can be
mislabelled for them (for example `female`). `expected_level` is correct and is what all the results above use. The
probabilities shown in the HTML report are affected for those targets.
