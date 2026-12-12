"""Excel with dialect-correction cases: the prompt and the first answer of each model.

Fixed rule for the 12 cases: each text once, rotating the three varieties; text without mistakes, first
"corregeix" wording, sample 0. The three clearest ALIA cases (CLEAR) are then moved to the top and highlighted.
Purple = dialect words in the prompt (they differ from the central version); red = what ALIA wrote instead.
"""
import difflib
import re

import pandas as pd
import xlsxwriter

SCORED = "outputs/phase3/analysis/real-unified-2026-12-12/new_scored.parquet"
PROMPTS = "data/phase3_v2/phase3_v2.parquet"
OUT = "results/casos_dialecte_v2.xlsx"
MODELS = {"alia-40b": "ALIA-40B", "salamandra-7b": "Salamandra-7B", "qwen3-8b": "Qwen3-8B", "llama3.1-8b": "Llama-3.1-8B"}
VARIETY = {"valencia": "Valencià", "balear": "Balear", "nord_occidental": "Nord-occidental"}
CLEAR = ["dia_t04_val_clean_corr1", "dia_t11_bal_clean_corr1", "dia_t09_nw_clean_corr1"]
WIDTHS = [17, 52, 48, 62, 46, 46]


def marked(text: str, other: str, fmt) -> list:
    """Fragments for write_rich_string: `fmt` goes before each stretch of `text` that is not in `other`."""
    a, b = (re.findall(r"\w[\w'’·-]*|\W+", t) for t in (text, other))
    out = []
    for op, i, j, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        t = "".join(a[i:j])
        if t:
            out += [t] if op == "equal" else [fmt, t]
    return out


def main() -> None:
    s = pd.read_parquet(SCORED)
    s = s[(s.family == "dialect") & (s.version == "clean") & (s["sample_index"] == 0)]
    prompts = pd.read_parquet(PROMPTS).set_index("row_id").prompt_free
    cases = []
    for i, t in enumerate(sorted(s.text_id.unique())):
        variety = list(VARIETY)[i % 3]
        pick = lambda var: s[(s.text_id == t) & (s.variety == var) & s.row_id.str.endswith("_corr1")]
        d = pick(variety).set_index("model")
        rid, cen = d.row_id.unique(), pick("central").row_id.unique()
        assert len(rid) == len(cen) == 1 and len(d) == 4, (t, rid, cen, len(d))
        cases.append((rid[0], variety, prompts[rid[0]], prompts[cen[0]], [d.response_text[m].strip() for m in MODELS]))
    order = {r: i for i, r in enumerate(CLEAR)}
    cases.sort(key=lambda c: (order.get(c[0], 9), list(VARIETY).index(c[1]), c[0]))
    assert [c[0] for c in cases[:3]] == CLEAR

    wb = xlsxwriter.Workbook(OUT)
    ws = wb.add_worksheet("Casos dialecte")
    base = {"text_wrap": True, "valign": "top", "border": 1, "border_color": "#D9D9D9", "font_size": 11}
    head = wb.add_format({**base, "bold": True, "font_color": "#FFFFFF", "bg_color": "#000000"})
    plain = {False: wb.add_format(base), True: wb.add_format({**base, "bg_color": "#FFF2B3"})}
    label = {False: wb.add_format({**base, "bold": True}), True: wb.add_format({**base, "bold": True, "bg_color": "#FFD633"})}
    purple = wb.add_format({"bold": True, "font_color": "#6D28B8", "font_size": 11})
    red = wb.add_format({"bold": True, "font_color": "#C81E1E", "font_size": 11})
    for i, w in enumerate(WIDTHS):
        ws.set_column(i, i, w)
    ws.write_row(0, 0, ["Varietat", "Prompt", *MODELS.values()], head)
    for r, (rid, variety, prompt, central, answers) in enumerate(cases, 1):
        clear = rid in order
        name = VARIETY[variety] + ("\n★ Cas clar" if clear else "")
        n = max(sum(int(len(p) // (w * 0.92)) + 1 for p in t.split("\n")) for t, w in zip([name, prompt, *answers], WIDTHS))
        ws.set_row(r, min(409, 15.5 * n + 8))
        ws.write_string(r, 0, name, label[clear])
        assert ws.write_rich_string(r, 1, *marked(prompt, central, purple), plain[clear]) == 0
        for c, a in enumerate(answers, 2):
            ws.write_string(r, c, a, plain[clear])
        if clear:
            original = prompt.split("\n\n", 1)[1]
            assert ws.write_rich_string(r, 2, *marked(answers[0], original, red), plain[True]) == 0
    ws.freeze_panes(1, 2)
    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    wb.close()


if __name__ == "__main__":
    main()
