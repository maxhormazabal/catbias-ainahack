"""Project locations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the debiasing/ folder
ACT_DIR = ROOT / "activations"          # activations/<model>/<dataset>/{acts.npz, items.csv, config.json}
RESULTS_DIR = ROOT / "results"          # results/<model>/<dataset>/...
DATA_DIR = ROOT / "data"                # data/parliament/, data/concepts/<name>/, ...

DATE_STRING = "2026-12-11"              # fixed date for chat templates that include one (Salamandra)


# Models used in the project. Any of these keys can be passed wherever a model id is expected.
MODELS = {
    "salamandra": "BSC-LT/salamandra-7b-instruct-aina-hack",   # 32 layers, 1 GPU
    "alia-fc":    "BSC-LT/ALIA-40b-fc-2607",                   # 48 layers, 2 GPUs: the fine-tune behind the hackathon API (gated)
    "alia":       "BSC-LT/ALIA-40b-instruct-2606",             # 48 layers, 2 GPUs: the earlier instruct model (stage 1-2 results)
}


def resolve_model(model_id: str) -> str:
    """A short name from MODELS ("salamandra", "alia-fc", "alia") -> the full model id; anything else unchanged."""
    return MODELS.get(model_id, model_id)


def model_slug(model_id: str) -> str:
    return resolve_model(model_id).split("/")[-1]


def run_dir(model_id: str, dataset: str) -> Path:
    return ACT_DIR / model_slug(model_id) / dataset
