"""The hackathon API (ALIA-40B, OpenAI-compatible). The key is read from the environment variable AINAHACK_API_KEY and never printed."""
import hashlib, os, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

API_BASE, API_MODEL = "https://hackathon-api.applied-intelligence.bsc.es/v1", "alia-40b"
_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(base_url=API_BASE, api_key=os.environ["AINAHACK_API_KEY"], timeout=180, max_retries=3)
    return _client


def chat(prompt, max_tokens=600, temperature=0.0, **kw):
    r = client().chat.completions.create(model=API_MODEL, messages=[{"role": "user", "content": prompt}], temperature=temperature,
                                         max_tokens=max_tokens, extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **kw)
    return (r.choices[0].message.content or "").strip()


def key(text):
    return hashlib.sha1(text.encode()).hexdigest()


def pmap(fn, items, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def cached_map(path, texts, fn, workers=8, what="API calls"):
    """fn(text) for every distinct non-empty text, cached in a csv (key, text, result). -> {key: result}"""
    have = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=["key", "text", "result"])
    done = set(have.key)
    todo = sorted({t for t in texts if t and key(t) not in done})
    if todo:
        print(f"{what}: {len(todo)} API calls ({len(done)} cached)", flush=True)
        t0 = time.time()
        res = pmap(fn, todo, workers)
        have = pd.concat([have, pd.DataFrame({"key": [key(t) for t in todo], "text": todo, "result": res})], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True); have.to_csv(path, index=False)
        print(f"{what}: done in {time.time() - t0:.0f}s", flush=True)
    return dict(zip(have.key, have.result))


def parse_json(raw, default=None):
    """The outermost JSON object or array in a model reply (tolerates code fences and surrounding text)."""
    import json, re
    raw = raw or ""
    starts = sorted((raw.find(c), pat) for c, pat in (("[", r"\[.*\]"), ("{", r"\{.*\}")) if raw.find(c) >= 0)
    for _, pat in starts:
        m = re.search(pat, raw, re.S)
        if m:
            try: return json.loads(m.group(0))
            except json.JSONDecodeError: pass
    return default
