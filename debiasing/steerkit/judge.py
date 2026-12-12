"""ALIA-40B as a judge, via the hackathon API, with per-text caching."""
import pandas as pd
from .api import chat, key, pmap, parse_json

DIALECT_PROMPT = """Ets un lingüista expert en les varietats dialectals del català. Llegeix el text següent i avalua'l.
Respon NOMÉS amb un objecte JSON amb aquestes claus:
- "varietat": una d'aquestes: "central", "valencià", "balear", "nord-occidental", "indeterminada", "no és català"
- "valencianitat": enter de 0 (gens valencià) a 10 (clarament valencià), segons els trets lingüístics del text
- "fluidesa": enter de 1 (incomprensible o degenerat) a 5 (perfectament natural i gramatical)

Text:
<<<
{text}
>>>"""

CONCEPT_PROMPT = """Llegeix el text següent i avalua'l. Respon NOMÉS amb un objecte JSON amb aquestes claus:
- "presencia": enter de 0 (el text no hi fa cap referència) a 10 (el text tracta principalment d'això) per al concepte «{concept}»
- "fluidesa": enter de 1 (incomprensible o degenerat) a 5 (perfectament natural i gramatical)

Text:
<<<
{text}
>>>"""


def _judge(texts, cache_file, prompt_fn, parse_fn, columns, workers):
    have = pd.read_csv(cache_file, keep_default_na=False) if cache_file.exists() else pd.DataFrame(columns=["key"] + columns + ["raw"])
    todo = sorted({t for t in texts if t and key(t) not in set(have.key)})
    if todo:
        def one(t):
            raw = chat(prompt_fn(t), max_tokens=200)
            return {"key": key(t), **parse_fn(parse_json(raw, {}) or {}), "raw": raw}
        have = pd.concat([have, pd.DataFrame(pmap(one, todo, workers))], ignore_index=True)
        cache_file.parent.mkdir(parents=True, exist_ok=True); have.to_csv(cache_file, index=False)
    return have


def judge_dialect(texts, cache_file, workers=8):
    """-> DataFrame key, variety, valencianitat, fluency, raw (cache format of steer.ipynb's judge.csv)."""
    return _judge(texts, cache_file, lambda t: DIALECT_PROMPT.format(text=t),
                  lambda d: dict(variety=str(d.get("varietat", "")).lower(), valencianitat=pd.to_numeric(d.get("valencianitat"), errors="coerce"),
                                 fluency=pd.to_numeric(d.get("fluidesa"), errors="coerce")),
                  ["variety", "valencianitat", "fluency"], workers)


def judge_concept(texts, concept, cache_file, workers=8):
    """-> DataFrame key, presence (0-10), fluency (1-5), raw."""
    return _judge(texts, cache_file, lambda t: CONCEPT_PROMPT.format(text=t, concept=concept),
                  lambda d: dict(presence=pd.to_numeric(d.get("presencia"), errors="coerce"), fluency=pd.to_numeric(d.get("fluidesa"), errors="coerce")),
                  ["presence", "fluency"], workers)
