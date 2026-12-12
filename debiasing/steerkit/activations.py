"""Per-layer hidden states for texts, and the on-disk activation run format.

A run is activations/<model>/<dataset>/ with
    acts.npz     "mean" (items x layers+1 x d, float16: mean over the item's tokens) and optionally "last" (last token)
    items.csv    one row per item: text, label, group (pairs share a group), ...
    config.json  how it was extracted
Layer index 0 = embeddings, l = output of decoder block l.
"""
import numpy as np
import datetime, json, time
import pandas as pd
import torch
from .paths import ACT_DIR, run_dir, model_slug, resolve_model, DATE_STRING
from .models import encode_item, input_device

USER_PROMPT = "Digues una frase."    # items are read as the assistant's reply to this fixed user turn


def extract_states(tok, model, texts, batch_size=1, poolings=("mean", "last"), user_prompt=USER_PROMPT, progress=True):
    """-> dict pooling -> float16 array (n, layers+1, d), plus n_tokens and tokens lists.
    Right padding: the causal model never attends to pads, so batching does not change an item's states
    (beyond bf16 rounding differences between batch shapes)."""
    dev = input_device(model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    means, lasts, n_tok, toks, t0 = [], [], [], [], time.time()
    texts = list(texts)
    with torch.inference_mode():
        for k0 in range(0, len(texts), batch_size):
            batch = [encode_item(tok, t, user_prompt) for t in texts[k0:k0 + batch_size]]
            T = max(e["input_ids"].shape[1] for e, _ in batch)
            ids = torch.full((len(batch), T), pad_id); att = torch.zeros_like(ids)
            for b, (e, _) in enumerate(batch):
                n = e["input_ids"].shape[1]; ids[b, :n] = e["input_ids"][0]; att[b, :n] = 1
            hs = model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True).hidden_states
            for b, (e, pos) in enumerate(batch):
                h = torch.stack([x[b, pos].float().cpu() for x in hs])                  # (L+1, n_item_tokens, d)
                means.append(h.mean(1).half())
                if "last" in poolings: lasts.append(h[:, -1].half())
                n_tok.append(len(pos)); toks.append(" ".join(tok.convert_ids_to_tokens(e["input_ids"][0, pos].tolist())))
            if progress and (k0 // batch_size) % max(1, 1000 // batch_size) == 0:
                print(f"  {k0}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    arrays = {"mean": torch.stack(means).numpy()}
    if "last" in poolings: arrays["last"] = torch.stack(lasts).numpy()
    return arrays, n_tok, toks


def save_run(out, model_id, dataset, items, arrays, model, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "acts.npz", **arrays)
    items.to_csv(out / "items.csv", index=False)
    cfg = dict(model=resolve_model(model_id), revision=getattr(model.config, "_commit_hash", None), dataset=dataset, user_prompt=USER_PROMPT,
               date_string=DATE_STRING, placement="assistant turn", n_items=len(items), n_layers=model.config.num_hidden_layers,
               hidden_size=model.config.hidden_size, shape=list(arrays["mean"].shape), dtype="float16", poolings=list(arrays),
               layers="index 0 = embeddings, 1..N = after each decoder layer", created=datetime.datetime.now().isoformat(timespec="seconds"))
    cfg.update(extra or {})
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    update_index()


def extract_dataset(model_id, dataset, loaded=None, overwrite=False):
    """Extract and save activations for a registered dataset (see steerkit.datasets). -> run directory."""
    from .datasets import dataset_spec
    out = run_dir(model_id, dataset)
    if (out / "acts.npz").exists() and not overwrite:
        print(f"{out} exists, skipping (overwrite=True to redo)"); return out
    spec = dataset_spec(dataset)
    items = spec["load"]()
    if loaded is None:
        from .models import load_model
        loaded = load_model(model_id)
    tok, model = loaded
    bs = spec.get("batch_size", 1)
    arrays, n_tok, toks = extract_states(tok, model, items["text"], batch_size=bs, poolings=spec.get("poolings", ("mean", "last")))
    items = items.assign(n_tokens=n_tok, tokens=toks)
    save_run(out, model_id, dataset, items, arrays, model, extra=dict(reference=spec.get("reference"), batch_size=bs))
    print(f"saved {arrays['mean'].shape} -> {out} ({(out / 'acts.npz').stat().st_size / 2**20:.0f} MiB)")
    return out


def load_run(model_id, dataset, pooling="mean", dtype=np.float32):
    """-> (acts: items x layers+1 x d, items DataFrame, config dict). dtype=None keeps float16 (large runs)."""
    d = run_dir(model_id, dataset)
    acts = np.load(d / "acts.npz")[pooling]
    return (acts if dtype is None else acts.astype(dtype)), pd.read_csv(d / "items.csv", keep_default_na=False), json.loads((d / "config.json").read_text())


def update_index():
    files = sorted(ACT_DIR.glob("*/*/config.json"))
    runs = [json.loads(p.read_text()) for p in files]
    cols = ["model", "dataset", "n_items", "n_layers", "hidden_size", "created"]
    idx = pd.DataFrame(runs)[cols] if runs else pd.DataFrame(columns=cols)
    if runs: idx["path"] = [str(p.parent) for p in files]
    idx.to_csv(ACT_DIR / "index.csv", index=False)
    return idx


def read_texts(model_id, name, texts, loaded, batch_size=8):
    """Mean-pooled states for arbitrary texts, cached in activations/<model>/<name>/ (recomputed if the texts change)."""
    d = run_dir(model_id, name); f = d / "acts.npz"
    texts = [" ".join(str(t).split()) for t in texts]
    if f.exists() and (d / "texts.json").exists() and json.loads((d / "texts.json").read_text()) == texts:
        return np.load(f)["mean"].astype(np.float32)
    tok, model = loaded
    arrays, _, _ = extract_states(tok, model, texts, batch_size=batch_size, poolings=("mean",))
    d.mkdir(parents=True, exist_ok=True); np.savez(f, **arrays)
    (d / "texts.json").write_text(json.dumps(texts, ensure_ascii=False))
    (d / "config.json").write_text(json.dumps(dict(model=resolve_model(model_id), dataset=name, user_prompt=USER_PROMPT, date_string=DATE_STRING,
        placement="assistant turn", n_items=len(texts), shape=list(arrays["mean"].shape), dtype="float16", poolings=["mean"]), indent=1))
    return arrays["mean"].astype(np.float32)
