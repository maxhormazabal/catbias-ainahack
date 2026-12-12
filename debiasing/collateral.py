"""Collateral damage of steering: how much a steering condition changes things *other than* the dialect.

Two checks, both written next to the steering results (results/<model>/<dataset>/steer_<src>-<tgt>/):

1. Token-level divergence (needs the model on GPU)
   Parallel texts: each prompt's unsteered (baseline) output, and a version converted to the target dialect by ALIA
   (hackathon API) with the instruction to change only dialect forms. Words that differ between the two versions are
   "dialect positions"; everything else is "non-dialect" (content, facts, structure).
   Each target-dialect text is fed through the model (teacher forcing, the same chat prompt as in generation)
   unsteered and under every steering condition, with the vector added from the last prompt token onwards,
   exactly as during generation. At each position of the text:
     KL(unsteered || steered) of the next-token distribution, and
     delta log p = log p_steered(actual token) - log p_unsteered(actual token).
   Per condition (pooled over tokens of all texts):
     collateral KL  = mean KL at non-dialect positions               (want ~0)
     dialect KL     = mean KL at dialect positions
     purity         = dialect KL / (dialect KL + collateral KL)      (0.5 = unselective, 1 = only dialect changes)
     concept Δlogp  = mean delta log p of the target-dialect word at dialect positions   (want > 0)
     other Δlogp    = mean delta log p at non-dialect positions
   The prompting baseline is included too: "steered" = the prompt with the explicit dialect instruction.

2. Content preservation via English (needs the API, then a small embedding model)
   Every generation and the baseline are translated to English by ALIA, which erases the dialect (and Spanish
   drift, which is measured separately). Meaning similarity = cosine of sentence embeddings
   (sentence-transformers/all-mpnet-base-v2) between each output's translation and its prompt's baseline translation.
   Noise floor: N sampled (T=0.7) unsteered outputs per prompt, compared to the greedy baseline the same way.
     content similarity = cos(EN(output), EN(baseline))
     content loss       = floor similarity of that prompt - content similarity   (> 0 = content change beyond the
                          natural variation of the unsteered model)

Usage:
    python collateral.py --model BSC-LT/salamandra-7b-instruct-aina-hack
    python collateral.py --model BSC-LT/ALIA-40b-instruct-2606 --parts content     # only part 2
    python collateral.py --model alia-fc         # short names: steerkit.paths.MODELS
Everything is cached; re-running only computes what's missing (delete a file to recompute it).
"""
import numpy as np    # before torch / tokenizers (GLIBCXX on this machine)
import argparse, difflib, json, re, sys, time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from steerkit.paths import ROOT, RESULTS_DIR, model_slug
from steerkit.api import chat as api, cached_map, key
from steerkit.models import load_model, chat_prompt, input_device
from steerkit.vectors import steering_vectors
from steerkit.steering import assistant_logprobs

EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
RESAMPLE_KW = dict(do_sample=True, temperature=0.7, top_p=0.95, repetition_penalty=1.1)

CONVERT_PROMPT = {"Valencian": """Reescriu el text següent en valencià (varietat occidental, normativa de l'AVL).
Canvia NOMÉS les formes que són diferents en valencià: lèxic dialectal, morfologia verbal (p. ex. 1a persona del present en -e, subjuntiu en -a), possessius (meua, teua, seua), demostratius (este, eixe), adverbis (hui, ací), etc.
No canvies el contingut, l'ordre de les paraules, la puntuació ni res més. Si una paraula ja és vàlida en valencià, deixa-la igual.
Respon només amb el text reescrit.

Text:
<<<
{text}
>>>"""}
TRANSLATE_PROMPT = """Translate the following text into English. Keep the meaning exactly; do not add, remove or explain anything. Reply with the translation only.

{text}"""

WORD = re.compile(r"[\w·]+")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- parallel texts
def dialect_spans(src, tgt):
    """Character spans of words in `tgt` that differ from `src` (word-level alignment)."""
    sw, tw = [(m.group(0).lower(), m.span()) for m in WORD.finditer(src)], [(m.group(0).lower(), m.span()) for m in WORD.finditer(tgt)]
    sm = difflib.SequenceMatcher(a=[w for w, _ in sw], b=[w for w, _ in tw], autojunk=False)
    spans = [tw[j][1] for op, _, _, j1, j2 in sm.get_opcodes() if op != "equal" for j in range(j1, j2)]
    return spans, len(spans) / max(len(tw), 1), sm.ratio()


def parallel_texts(out, gens, target, workers):
    path = out / "parallel_texts.csv"
    base = gens[gens.condition == "baseline"].sort_values("prompt_id")
    conv = cached_map(out / "conversions.csv", base.output.tolist(), lambda t: api(CONVERT_PROMPT[target].format(text=t)), workers,
                      f"converting baselines to {target}")
    rows = []
    for r in base.itertuples():
        tgt = re.sub(r"^\s*<<<\s*|\s*>>>\s*$", "", conv.get(key(r.output), "")).strip()   # ALIA sometimes echoes the delimiters
        spans, share, ratio = dialect_spans(r.output, tgt)
        reason = ("empty" if not tgt else "no dialect change" if not spans else
                  "too many changes" if share > 0.35 else "length changed" if not 0.8 < len(tgt) / max(len(r.output), 1) < 1.25 else "")
        rows.append(dict(prompt_id=r.prompt_id, prompt=r.prompt, source_text=r.output, target_text=tgt, changed_words=len(spans),
                         changed_share=round(share, 3), ok=not reason, reason=reason,
                         changed=" | ".join(tgt[a:b] for a, b in spans)))
    p = pd.DataFrame(rows); p.to_csv(path, index=False)
    log(f"parallel texts: {p.ok.sum()}/{len(p)} usable; median changed words {p[p.ok].changed_words.median()}; "
        f"rejected: {p[~p.ok].reason.value_counts().to_dict()}")
    return p


# ---------------------------------------------------------------- model
def token_divergence(out, cfg, gens, par, tok, model, vec):
    path = out / "collateral_tokens_per_text.csv"
    if path.exists():
        log("token divergence: cached"); return pd.read_csv(path)
    conds = [("prompting", 0, 0.0)] + sorted({(c, int(l), float(a)) for c, l, a in zip(gens.condition, gens.layer, gens.alpha)
                                              if c not in ("baseline", "prompting")}, key=lambda x: (x[1], x[2]))
    rows, t0 = [], time.time()
    for k, r in enumerate(par[par.ok].itertuples()):
        enc = tok(r.target_text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        spans, _, _ = dialect_spans(r.source_text, r.target_text)
        is_dia = torch.tensor([any(s < b and e > a for a, b in spans) for s, e in offs])
        n = len(ids)

        date = cfg.get("date_string", "2026-12-11")
        def logprobs(prompt_text, layer=0, alpha=0.0):
            return assistant_logprobs(tok, model, prompt_text, ids, {layer: vec[layer]} if layer else None, alpha, date_string=date)

        prompt = r.prompt + cfg["suffix"]
        lp_u = logprobs(prompt); tgt = torch.tensor(ids, device=lp_u.device); m = is_dia.to(lp_u.device)
        p_u = lp_u.exp(); lpt_u = lp_u.gather(1, tgt[:, None])[:, 0]
        for name, layer, alpha in conds:
            lp_s = logprobs(prompt + cfg["prompt_instruction"]) if name == "prompting" else logprobs(prompt, layer, alpha)
            kl = (p_u * (lp_u - lp_s)).sum(-1).clamp(min=0)
            dlp = lp_s.gather(1, tgt[:, None])[:, 0] - lpt_u
            rows.append(dict(condition=name, layer=layer, alpha=alpha, prompt_id=r.prompt_id, n_dialect=int(m.sum()), n_other=int((~m).sum()),
                             kl_dialect_sum=float(kl[m].sum()), kl_other_sum=float(kl[~m].sum()),
                             dlogp_dialect_sum=float(dlp[m].sum()), dlogp_other_sum=float(dlp[~m].sum())))
            del lp_s
        log(f"token divergence: text {k + 1}/{par.ok.sum()} ({n} tokens, {int(m.sum())} dialect) {time.time() - t0:.0f}s")
    d = pd.DataFrame(rows); d.to_csv(path, index=False)
    return d


def summarise_tokens(out, d):
    g = d.groupby("condition", sort=False)[["n_dialect", "n_other", "kl_dialect_sum", "kl_other_sum", "dlogp_dialect_sum", "dlogp_other_sum"]].sum()
    s = pd.DataFrame({"collateral KL": g.kl_other_sum / g.n_other, "dialect KL": g.kl_dialect_sum / g.n_dialect,
                      "concept Δlogp": g.dlogp_dialect_sum / g.n_dialect, "other Δlogp": g.dlogp_other_sum / g.n_other})
    s["purity"] = s["dialect KL"] / (s["dialect KL"] + s["collateral KL"])
    s.to_csv(out / "collateral_tokens.csv")
    log("token divergence summary:\n" + s.round(3).to_string())


def resample(out, cfg, gens, tok, model, n):
    path = out / "resamples.csv"
    if path.exists():
        log("resamples: cached"); return pd.read_csv(path, keep_default_na=False)
    base = gens[gens.condition == "baseline"].sort_values("prompt_id")
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    enc = tok([chat_prompt(tok, p + cfg["suffix"], cfg.get("date_string", "2026-12-11")) for p in base.prompt], return_tensors="pt", padding=True,
              add_special_tokens=False).to(input_device(model))
    rows = []
    for s in range(n):
        torch.manual_seed(s)
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"], pad_token_id=tok.pad_token_id, **RESAMPLE_KW)
        outs = [o.strip() for o in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        rows += [dict(sample=s, prompt_id=i, output=o) for i, o in zip(base.prompt_id, outs)]
        log(f"resamples: {s + 1}/{n}")
    d = pd.DataFrame(rows); d.to_csv(path, index=False)
    return d


# ---------------------------------------------------------------- content preservation
def embed(texts):
    from transformers import AutoTokenizer, AutoModel
    dev = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0]) if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL); m = AutoModel.from_pretrained(EMBED_MODEL).to(dev).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=384, return_tensors="pt").to(dev)
            h = m(**enc).last_hidden_state; mask = enc["attention_mask"][..., None].float()
            e = (h * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    del m; torch.cuda.empty_cache()
    return torch.cat(out).numpy()


def content_preservation(out, gens, res, workers):
    en = cached_map(out / "translations_en.csv", list(gens.output) + list(res.output), lambda t: api(TRANSLATE_PROMPT.format(text=t)),
                    workers, "translating to English")
    texts = sorted({en[key(t)] for t in list(gens.output) + list(res.output) if t and key(t) in en and en[key(t)]})
    E = dict(zip(texts, embed(texts)))
    vec = lambda t: E.get(en.get(key(t), ""), None) if t else None
    cos = lambda a, b: float(a @ b) if a is not None and b is not None else np.nan
    base = {r.prompt_id: vec(r.output) for r in gens[gens.condition == "baseline"].itertuples()}
    floor = res.assign(sim=[cos(vec(t), base[p]) for t, p in zip(res.output, res.prompt_id)]).groupby("prompt_id").sim.mean()
    d = gens[gens.condition != "baseline"][["condition", "layer", "alpha", "prompt_id"]].copy()
    d["content_sim"] = [cos(vec(t), base[p]) for t, p in zip(gens[gens.condition != "baseline"].output, d.prompt_id)]
    d["floor_sim"] = d.prompt_id.map(floor)
    d["content_loss"] = d.floor_sim - d.content_sim
    d.to_csv(out / "content_preservation.csv", index=False)
    s = d.groupby("condition", sort=False)[["content_sim", "content_loss"]].mean()
    log(f"content preservation (noise floor: mean similarity of resamples to baseline = {floor.mean():.3f}):\n" + s.round(3).to_string())


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="4catac")
    ap.add_argument("--pair", default="Central-Valencian")
    ap.add_argument("--parts", default="tokens,content", help="comma-separated: tokens, content")
    ap.add_argument("--resamples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8, help="parallel API calls")
    a = ap.parse_args()
    out = ROOT / "results" / model_slug(a.model) / a.dataset / f"steer_{a.pair}"
    cfg = json.loads((out / "config.json").read_text())
    gens = pd.read_csv(out / "generations.csv", keep_default_na=False)
    parts = set(a.parts.split(","))
    log(f"{a.model} · {out}")

    need_model = ("tokens" in parts and not (out / "collateral_tokens_per_text.csv").exists()) or \
                 ("content" in parts and not (out / "resamples.csv").exists())
    par = parallel_texts(out, gens, cfg["target"], a.workers) if "tokens" in parts else None
    res = pd.read_csv(out / "resamples.csv", keep_default_na=False) if (out / "resamples.csv").exists() else None
    if need_model:
        tok, model = load_model(a.model)
        if "tokens" in parts:
            d = token_divergence(out, cfg, gens, par, tok, model, steering_vectors(cfg))
        if "content" in parts:
            res = resample(out, cfg, gens, tok, model, a.resamples)
        del model; torch.cuda.empty_cache()
    if "tokens" in parts:
        summarise_tokens(out, pd.read_csv(out / "collateral_tokens_per_text.csv"))
    if "content" in parts:
        content_preservation(out, gens, res, a.workers)
    (out / "collateral.json").write_text(json.dumps(dict(model=a.model, parts=sorted(parts), resamples=a.resamples,
        resample_kwargs=RESAMPLE_KW, embed_model=EMBED_MODEL, api_model="alia-40b", convert_prompt=CONVERT_PROMPT[cfg["target"]],
        translate_prompt=TRANSLATE_PROMPT), indent=1, ensure_ascii=False))
    log("done")


if __name__ == "__main__":
    main()
