"""Steering hooks, generation and teacher-forced log-probs.

A hook acts on the output of decoder block l (= hidden_states[l] in the activation numbering), at some positions:
    mode="add"     h <- h + alpha * v                       (alpha < 0 pushes away from the concept)
    mode="ablate"  h <- h - alpha * (h . u) u,  u = v/|v|   (alpha = 1 removes the component along v; directional ablation)
positions:
    "generation"   during generation: the last prompt token at prefill, then every generated token (steer.ipynb's setting)
    "all"          every position, prompt included
    "prompt"       the prompt tokens only (the prefill pass), not the generated tokens: e.g. ablation that changes how
                   the input is read without acting on what the model writes
    slice          those positions of a single forward pass (teacher forcing)
    int k          positions >= k (teacher forcing: from the last prompt token on)
"""
import numpy as np
from contextlib import contextmanager
import torch
from .models import chat_prompt, input_device
from .paths import DATE_STRING


@contextmanager
def steer(model, vectors, alpha=1.0, mode="add", positions="generation"):
    """vectors: {layer: 1-D array}. Several layers at once are allowed (e.g. ablation at every layer)."""
    if alpha == 0 or not vectors:
        yield; return
    assert mode in ("add", "ablate"), mode
    handles = []
    for layer, vec in vectors.items():
        if layer < 1: continue
        v = torch.as_tensor(np.asarray(vec, dtype=np.float32))
        u = v / v.norm().clamp_min(1e-12)

        def hook(module, args, output, v=v, u=u):
            h = output[0] if isinstance(output, tuple) else output
            if positions == "generation": sl = slice(h.shape[1] - 1, None) if h.shape[1] > 1 else slice(None)
            elif positions == "all": sl = slice(None)
            elif positions == "prompt":
                if h.shape[1] == 1: return output              # a decoding step (one new token): leave it alone
                sl = slice(None)
            elif isinstance(positions, slice): sl = positions
            else: sl = slice(int(positions), None)
            h = h.clone()
            if mode == "add":
                h[:, sl] += (alpha * v).to(h.device, h.dtype)
            else:
                uu = u.to(h.device)
                seg = h[:, sl].float()
                h[:, sl] = (seg - alpha * (seg @ uu)[..., None] * uu).to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        handles.append(model.model.layers[layer - 1].register_forward_hook(hook))
    try:
        yield
    finally:
        for hd in handles: hd.remove()


def generate(tok, model, user_texts, vectors=None, alpha=0.0, mode="add", positions="generation",
             max_new_tokens=120, batch_size=30, date_string=DATE_STRING, **gen_kw):
    """Chat-formatted generation for a list of user messages, optionally steered. Greedy unless gen_kw says otherwise."""
    gen_kw = {"do_sample": False, **gen_kw}
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    dev, outs = input_device(model), []
    for i in range(0, len(user_texts), batch_size):
        enc = tok([chat_prompt(tok, t, date_string) for t in user_texts[i:i + batch_size]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        with steer(model, vectors, alpha, mode, positions), torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **gen_kw)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]


def assistant_logprobs(tok, model, user_text, text_ids, vectors=None, alpha=0.0, mode="add", date_string=DATE_STRING):
    """Teacher forcing: log-softmax next-token distributions at each position of a fixed assistant reply (token ids),
    with steering from the last prompt token on (as in generation). -> (n_tokens, vocab) float32 on the logits device."""
    p_ids = tok(chat_prompt(tok, user_text, date_string), add_special_tokens=False)["input_ids"]
    n = len(text_ids)
    x = torch.tensor([p_ids + list(text_ids)], device=input_device(model))
    with steer(model, vectors, alpha, mode, positions=len(p_ids) - 1), torch.inference_mode():
        lg = model(input_ids=x, logits_to_keep=n + 1).logits[0, :n].float()
    return torch.log_softmax(lg, -1)
