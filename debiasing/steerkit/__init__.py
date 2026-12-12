"""steerkit: shared code for probing and steering the AINA models.

Modules
    paths        where things live (activations/, results/, data/)
    models       load a model across the freest GPUs; chat formatting; token positions of an item
    activations  extract per-layer hidden states for a list of texts; the on-disk run format (acts.npz, items.csv, config.json)
    datasets     concept datasets: 4catac, parliament, and generated concept datasets (data/concepts/<name>/)
    vectors      difference-of-means concept vectors per layer; rescaling
    steering     forward hooks that add or ablate a direction; generation; teacher-forced log-probs
    api          the hackathon API (ALIA-40B) with cached, parallel calls
    judge        ALIA-as-judge prompts (dialect; concept presence + fluency)
    dialect      Valencian/Central marker lexicon and text metrics
    results      load and summarise steering runs (used by results_steering.ipynb and make_reports.py)
    probes       span-fitted L2 logistic regression (exact, fast for n << d)
    concepts     dynamic concept steering: generate a concept dataset on the fly, compute its vector, steer generations
    display      HTML cards with highlighted words, for notebooks

Import what you need, e.g. `from steerkit.models import load_model`. Nothing heavy is imported at package level.
"""
