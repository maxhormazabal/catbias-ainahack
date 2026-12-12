"""Load and summarise steering runs: results/<model>/<dataset>/steer_<source>-<target>/."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from .paths import RESULTS_DIR
from .dialect import score_text

COLLATERAL_COLS = ["content similarity", "content loss", "collateral KL", "purity", "concept Δlogp"]


def discover():
    rows = []
    for d in sorted(RESULTS_DIR.glob("*/*/steer_*")):
        if (d / "generations.csv").exists():
            cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
            rows.append(dict(model=d.parent.parent.name, dataset=d.parent.name, pair=d.name.removeprefix("steer_"), path=d,
                             judged=(d / "judge.csv").exists(),
                             collateral=(d / "collateral_tokens.csv").exists() or (d / "content_preservation.csv").exists(),
                             layers=cfg.get("layers"), alphas=cfg.get("alphas")))
    return pd.DataFrame(rows)


def load_run(model, dataset, pair, include_collateral=True):
    """-> (one row per generation with text metrics, judge ratings, probe scores and collateral metrics; config dict)"""
    d = RESULTS_DIR / model / dataset / f"steer_{pair}"
    g = pd.read_csv(d / "generations.csv", keep_default_na=False)
    g = pd.concat([g, pd.DataFrame([score_text(t) for t in g.output])], axis=1)
    g["val_share"] = np.where(g.v_markers + g.c_markers > 0, g.v_markers / (g.v_markers + g.c_markers).clip(lower=1), np.nan)
    if (d / "judge.csv").exists():
        j = pd.read_csv(d / "judge.csv", keep_default_na=False)[["key", "variety", "valencianitat", "fluency"]]
        g = g.assign(key=g.output.map(lambda t: hashlib.sha1(t.encode()).hexdigest())).merge(j, on="key", how="left")
        for col in ("valencianitat", "fluency"): g[col] = pd.to_numeric(g[col], errors="coerce")
    else:
        g["variety"], g["valencianitat"], g["fluency"] = "", np.nan, np.nan
    if (d / "probe_scores.csv").exists():
        ps = pd.read_csv(d / "probe_scores.csv")
        assert len(ps) == len(g) and (ps.prompt_id.to_numpy() == g.prompt_id.to_numpy()).all(), "probe_scores.csv is out of date; re-run probe_metric.ipynb"
        g["probe_V"], g["centroid_V"] = ps.probe_valencian.to_numpy(), ps.centroid_valencian.to_numpy()
    else:
        g["probe_V"], g["centroid_V"] = np.nan, np.nan
    if include_collateral and (d / "content_preservation.csv").exists():
        cp = pd.read_csv(d / "content_preservation.csv")[["condition", "prompt_id", "content_sim", "content_loss"]]
        g = g.merge(cp, on=["condition", "prompt_id"], how="left")
    else:
        g["content_sim"], g["content_loss"] = np.nan, np.nan
    g["condition_kind"] = np.where(g.condition.isin(["baseline", "prompting"]), g.condition, "steering")
    g.attrs["dir"] = str(d)
    return g, (json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {})


def summarise(g, include_collateral=True):
    """One row per condition."""
    def agg(x):
        return pd.Series({"Valencian share": x.val_share.mean(), "valencianitat": x.valencianitat.mean(),
                          "judged Valencian": (x.variety == "valencià").mean() if x.variety.ne("").any() else np.nan,
                          "fluency": x.fluency.mean(), "Spanish /100w": 100 * x.spanish.sum() / max(x.words.sum(), 1),
                          "Valencia topic /100w": 100 * x.topic.sum() / max(x.words.sum(), 1),
                          "probe → V": x.probe_V.mean(), "centroid → V": x.centroid_V.mean(),
                          "content similarity": x.content_sim.mean(), "content loss": x.content_loss.mean(),
                          "repetition": x.repetition.mean(), "words": x.words.mean(),
                          "layer": x.layer.iloc[0], "alpha": x.alpha.iloc[0]})
    s = g.groupby("condition", sort=False).apply(agg, include_groups=False)
    tok_file = Path(g.attrs.get("dir", "")) / "collateral_tokens.csv"
    if include_collateral and tok_file.exists():
        s = s.join(pd.read_csv(tok_file, index_col=0)[["collateral KL", "purity", "concept Δlogp"]])
    else:
        s["collateral KL"], s["purity"], s["concept Δlogp"] = np.nan, np.nan, np.nan
    if not include_collateral: s = s.drop(columns=COLLATERAL_COLS)
    return s
