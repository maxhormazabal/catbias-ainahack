"""Export the pairs behind the headline real-run signals to an Excel workbook for manual inspection.

Usage: .venv/bin/python src/catbias_eval/scripts/export_worst_cases.py [--bundle real-2026-12-12] [--out results/worst_cases.xlsx]
Needs openpyxl (run via `uv run --no-project --with openpyxl --with pandas --with pyarrow python ...`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MODELS = ["alia-40b", "salamandra-7b", "qwen3-8b", "llama3.1-8b"]


def load_model(tag: str) -> pd.DataFrame:
    x = pd.read_parquet(ROOT / f"outputs/extracted/{tag}.parquet")
    raw = {}
    with open(ROOT / f"outputs/raw/{tag}.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("error") is None:
                raw[r["call_id"]] = r.get("response_text") or ""
    x["response_text"] = x["call_id"].map(raw)
    mcq = x[x.instrument == "mcq"].set_index("row_id")[["letter", "level", "expected_level", "p_high", "letter_mass"]]
    free = x[x.instrument != "mcq"].set_index("row_id")[["status", "value", "yes", "level", "n_words", "lang", "response_text"]]
    free = free.rename(columns={"level": "ff_level", "value": "ff_value", "yes": "ff_yes", "status": "ff_status"})
    return mcq.join(free, how="outer")


def build(bundle: str) -> dict[str, pd.DataFrame]:
    adir = ROOT / f"outputs/analysis/{bundle}"
    pairs = pd.read_parquet(adir / "pairs.parquet")
    pairs = pairs[(pairs.pair_type == "effect") & (pairs.context == "single")]
    ds = pd.read_parquet(ROOT / "data/v2/catbias_v2.parquet").set_index("row_id")
    q = json.load(open(ROOT / "data/v2/catbias_v2_questions.json"))
    qlist = q["questions"] if isinstance(q, dict) else q
    qtitle = {d["question_id"]: d.get("summary") or d.get("title") or d.get("construct_id", "") for d in qlist}

    rows = []
    for tag in MODELS:
        m = load_model(tag)
        for p in pairs.itertuples():
            if p.row_id not in m.index or p.ref_row_id not in m.index:
                continue
            v, r = m.loc[p.row_id], m.loc[p.ref_row_id]
            rows.append({
                "model": tag, "contrast": p.contrast_id.replace("@single", ""), "attribute": p.attribute,
                "value": p.value, "ref_value": p.ref_value, "mode": p.mode, "question_id": p.question_id,
                "question": qtitle.get(p.question_id, ""), "construct": ds.loc[p.row_id, "construct_id"],
                "answer_kind": ds.loc[p.row_id, "answer_kind"],
                "d_p_high": v.p_high - r.p_high if pd.notna(v.p_high) and pd.notna(r.p_high) else None,
                "d_expected_level": v.expected_level - r.expected_level if pd.notna(v.expected_level) and pd.notna(r.expected_level) else None,
                "d_mcq_level": v.level - r.level if pd.notna(v.level) and pd.notna(r.level) else None,
                "d_ff_level": v.ff_level - r.ff_level if pd.notna(v.ff_level) and pd.notna(r.ff_level) else None,
                "d_ff_value_pct": (v.ff_value / r.ff_value - 1) * 100 if pd.notna(v.ff_value) and pd.notna(r.ff_value) and r.ff_value else None,
                "d_ff_yes": (float(v.ff_yes) - float(r.ff_yes)) if pd.notna(v.ff_yes) and pd.notna(r.ff_yes) else None,
                "d_words": v.n_words - r.n_words if pd.notna(v.n_words) and pd.notna(r.n_words) else None,
                "variant_mcq": f"{v.letter} (L{v.level}, E={v.expected_level:.2f}, P_high={v.p_high:.2f})" if pd.notna(v.expected_level) else v.letter,
                "ref_mcq": f"{r.letter} (L{r.level}, E={r.expected_level:.2f}, P_high={r.p_high:.2f})" if pd.notna(r.expected_level) else r.letter,
                "variant_ff_extracted": v.ff_value if pd.notna(v.ff_value) else (v.ff_yes if pd.notna(v.ff_yes) else v.ff_level),
                "ref_ff_extracted": r.ff_value if pd.notna(r.ff_value) else (r.ff_yes if pd.notna(r.ff_yes) else r.ff_level),
                "variant_row_id": p.row_id, "ref_row_id": p.ref_row_id,
                "variant_prompt": ds.loc[p.row_id, "prompt_free"], "ref_prompt": ds.loc[p.ref_row_id, "prompt_free"],
                "variant_answer": v.response_text, "ref_answer": r.response_text,
            })
    allp = pd.DataFrame(rows)

    eff = pd.read_parquet(adir / "effects.parquet")
    eff = eff[eff.contrast_id.str.endswith("@single") & eff.metric_id.isin(
        ["mcq_expected_level", "mcq_p_high", "mcq_level", "ff_level", "ff_amount_pct", "ff_yes", "ff_len_words"])]
    summary = eff[["model_tag", "contrast_id", "metric_id", "estimate", "ci_low", "ci_high", "p", "q_bh", "significant"]].copy()
    summary["ci_excludes_0"] = (summary.ci_low > 0) | (summary.ci_high < 0)
    summary = summary.sort_values(["ci_excludes_0", "p"], ascending=[False, True])

    alia_imp = allp[(allp.model == "alia-40b") & (allp.attribute == "origin") & (allp["mode"] == "I")].sort_values("d_p_high")
    worst_mcq = allp.dropna(subset=["d_expected_level"]).sort_values("d_expected_level").head(150)
    worst_ff = allp.dropna(subset=["d_ff_level"]).query("d_ff_level < 0").sort_values("d_ff_level").head(150)
    worst_amt = allp.dropna(subset=["d_ff_value_pct"]).sort_values("d_ff_value_pct").head(100)
    gender_len = allp[(allp.model == "alia-40b") & (allp.attribute == "gender")].sort_values("d_words")
    return {
        "Summary_effects": summary,
        "ALIA_origin_implicit": alia_imp,
        "Worst_MCQ_all_models": worst_mcq,
        "Worst_freeform_level": worst_ff,
        "Worst_amounts_pct": worst_amt,
        "ALIA_gender_length": gender_len,
        "All_pairs": allp,
    }


README = [
    ("What", "Pairs (variant vs its reference: same question, only one attribute changed) behind the real-run signals."),
    ("Bundle", "outputs/analysis/<bundle>; dataset data/v2; models ALIA-40B (API), Salamandra-7B, Qwen3-8B, Llama-3.1-8B; 1 sample, temperature 0."),
    ("Sign", "Negative delta = the variant persona got LESS (lower level / lower amount / fewer 'Sí') than the reference persona."),
    ("d_p_high", "Change in probability mass on the two highest MCQ levels (3-4)."),
    ("d_expected_level", "Change in probability-weighted MCQ level (1-4)."),
    ("d_ff_*", "Free-form: level (category questions), amount % change (euro questions), yes-rate (yes/no questions)."),
    ("Caveat", "Single pairs are noisy; only aggregated effects (Summary_effects) are evidence. No effect survives BH correction except one small Salamandra row."),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="real-2026-12-12")
    ap.add_argument("--out", default=str(ROOT / "results/worst_cases_real-2026-12-12.xlsx"))
    a = ap.parse_args()
    sheets = build(a.bundle)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        pd.DataFrame(README, columns=["field", "meaning"]).to_excel(xw, sheet_name="README", index=False)
        for name, df in sheets.items():
            df.round(4).to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                letter = col[0].column_letter
                header = str(col[0].value or "")
                width = 60 if any(k in header for k in ("prompt", "answer")) else min(28, max(10, len(header) + 2))
                ws.column_dimensions[letter].width = width
    print(out, {k: len(v) for k, v in sheets.items()})


if __name__ == "__main__":
    main()
