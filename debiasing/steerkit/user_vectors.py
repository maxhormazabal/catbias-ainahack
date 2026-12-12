"""Dialect vectors from text read in the USER turn (how the model represents the user's input), as opposed to the
assistant-turn vectors (dialect_vectors/valencian-central: the sentence placed as the model's own reply, which steers
what the model writes).

Each parliament sentence is put inside a user message, wrapped in one of several task instructions (rotated so the
vector is not tied to one task), and read once. Two poolings:
    mean   mean over the sentence's own tokens: how the input is represented while it is read
           -> for prompt-side steering (amplify_positions="prompt" / ablate_positions="prompt")
    last   the last prompt token (where the reply starts): what the model has concluded about the input
Use from a notebook that already has the model loaded:
    from steerkit.user_vectors import build_user_vectors
    build_user_vectors(cs.tok, cs.model, cs.model_id, n_pairs=2000)
    c = cs.vector_concept("valencian-central_user", folder="dialect_vectors")          # mean pooling
    c_last = cs.vector_concept("valencian-central_user_last", folder="dialect_vectors")
"""
import json, time
import numpy as np
import pandas as pd
import torch
from .datasets import load_parliament
from .models import chat_prompt, input_device
from .paths import ACT_DIR, RESULTS_DIR, model_slug

TEMPLATES = [
    "Corregeix les errades d'aquest text:\n\n{text}",
    "Resumeix aquest text en una frase:\n\n{text}",
    "Tradueix aquest text a l'anglès:\n\n{text}",
    "Què en penses, d'aquesta frase?\n\n{text}",
    "{text}",
]


def encode_user(tok, text, template):
    """User turn containing `text` (inside `template`), ending where the reply starts -> (input ids, positions of text's tokens)."""
    prompt = chat_prompt(tok, template.format(text=text))
    start = prompt.rindex(text); end = start + len(text)
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
    pos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < end and e > start]
    assert pos, f"text tokens not found: {text[:60]!r}"
    return enc["input_ids"], pos


def read_user_states(tok, model, items, batch_size=8, progress=True):
    """items: DataFrame with text, template -> {"mean": (n, L+1, d), "last": (n, L+1, d)} float16. Right padding:
    the causal model never attends to the pads, so batching does not change an item's states."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dev, n = input_device(model), len(items)
    mean, last, t0 = None, None, time.time()
    enc = [encode_user(tok, r.text, r.template) for r in items.itertuples()]
    for k0 in range(0, n, batch_size):
        batch = enc[k0:k0 + batch_size]; T = max(len(ids) for ids, _ in batch)
        ids = torch.full((len(batch), T), pad); att = torch.zeros_like(ids)
        for b, (x, _) in enumerate(batch):
            ids[b, :len(x)] = torch.tensor(x); att[b, :len(x)] = 1
        with torch.inference_mode():
            hs = model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True).hidden_states
        H = torch.stack([h.float().cpu() for h in hs], 2)                       # (b, T, L+1, d)
        if mean is None:
            mean = np.zeros((n, H.shape[2], H.shape[3]), np.float16); last = np.zeros_like(mean)
        for b, (x, pos) in enumerate(batch):
            mean[k0 + b] = H[b, pos].mean(0).numpy(); last[k0 + b] = H[b, len(x) - 1].numpy()
        if progress and (k0 // batch_size) % 25 == 0:
            print(f"  {k0 + len(batch)}/{n} ({time.time() - t0:.0f}s)", flush=True)
    return {"mean": mean, "last": last}


def _vector(X, items, test_groups):
    """Valencian - Central difference of means on the training pairs; held-out AUC and pair accuracy per layer."""
    from sklearn.metrics import roc_auc_score
    tr = ~items.group.isin(test_groups).values; isV = (items.label == "Valencian").values
    L = X.shape[1] - 1
    v = np.zeros((L + 1, X.shape[2]), np.float32); hnorm = np.zeros(L + 1, np.float32); diag = []
    for l in range(L + 1):
        H = X[:, l].astype(np.float32)
        hnorm[l] = np.linalg.norm(H, axis=1).mean()
        v[l] = H[tr & isV].mean(0) - H[tr & ~isV].mean(0)
        s = H[~tr] @ (v[l] / max(np.linalg.norm(v[l]), 1e-12))
        P = pd.DataFrame(dict(g=items.group.values[~tr], V=isV[~tr], s=s)).pivot_table(index="g", columns="V", values="s")
        diag.append(dict(layer=l, **{"|v|/|h|": np.linalg.norm(v[l]) / hnorm[l],
                                     "held-out AUC": roc_auc_score(isV[~tr], s) if l else 0.5,
                                     "pair accuracy": float((P[True] > P[False]).mean()) if l else 0.5}))
    return v, hnorm, pd.DataFrame(diag).set_index("layer")


def build_user_vectors(tok, model, model_id, n_pairs=2000, templates=TEMPLATES, batch_size=8, seed=0, overwrite=False,
                       name="valencian-central_user"):
    """Read n_pairs parliament pairs (both sides) as user input, cache the states, build and save the vectors
    (results/<model>/dialect_vectors/<name>.npz for mean pooling, <name>_last.npz for the last prompt token).
    Each pair gets one template, the same for both sides, so the template cancels in the difference.
    -> per-layer diagnostics (both poolings) and the cosine with the assistant-turn vector."""
    slug = model_slug(model_id)
    adir = ACT_DIR / slug / "parliament_user"; adir.mkdir(parents=True, exist_ok=True)
    cached_n = json.loads((adir / "config.json").read_text()).get("n_pairs") if (adir / "config.json").exists() else None
    if (adir / "acts.npz").exists() and not overwrite and cached_n == n_pairs:
        items = pd.read_csv(adir / "items.csv", keep_default_na=False); z = np.load(adir / "acts.npz")
        X = {"mean": z["mean"], "last": z["last"]}
        print(f"cached: {len(items)} items in {adir}")
    else:
        P = load_parliament()
        rng = np.random.default_rng(seed)
        keep = rng.choice(P.group.unique(), size=min(n_pairs, P.group.nunique()), replace=False)
        items = P[P.group.isin(keep)].reset_index(drop=True)
        tmpl = {g: templates[i % len(templates)] for i, g in enumerate(keep)}
        items["template"] = items.group.map(tmpl)
        print(f"reading {len(items)} items ({len(keep)} pairs) as user input, {len(templates)} templates")
        X = read_user_states(tok, model, items, batch_size)
        np.savez(adir / "acts.npz", **X); items.to_csv(adir / "items.csv", index=False)
        (adir / "config.json").write_text(json.dumps(dict(model=model_id, dataset="parliament", placement="user turn",
            templates=templates, n_pairs=n_pairs, n_items=len(items), poolings=["mean", "last"], seed=seed,
            created=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False))
    groups = items.group.unique()
    test = set(np.random.default_rng(seed + 1).choice(groups, size=len(groups) // 5, replace=False))
    out = RESULTS_DIR / slug / "dialect_vectors"; out.mkdir(parents=True, exist_ok=True)
    asst = out / "valencian-central.npz"
    va = np.load(asst)["v"] if asst.exists() else None
    report = {}
    for pooling, suffix in (("mean", ""), ("last", "_last")):
        v, hnorm, d = _vector(X[pooling], items, test)
        if va is not None:
            d["cos with assistant-turn vector"] = [float(v[l] @ va[l] / max(np.linalg.norm(v[l]) * np.linalg.norm(va[l]), 1e-12)) for l in range(len(v))]
        np.savez(out / f"{name}{suffix}.npz", v=v, hnorm=hnorm); d.to_csv(out / f"{name}{suffix}_diagnostics.csv")
        (out / f"{name}{suffix}.json").write_text(json.dumps(dict(axis="dialect", target="Valencian", reference="Central",
            source="parliament pairs read as user input", placement="user turn", pooling=pooling,
            n_train_pairs=int(len(groups) - len(test)), n_test_pairs=len(test), model=model_id,
            created=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
        report[pooling] = d
        print(f"{name}{suffix} ({pooling} pooling): best held-out AUC {d['held-out AUC'].iloc[1:].max():.3f} at L{int(d['held-out AUC'].iloc[1:].idxmax())}")
    return report
