"""Loading models and formatting chat inputs."""
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # number GPUs as nvidia-smi does (torch's default order differs on this mixed A40/L40S machine)
import numpy as np    # noqa: F401  (import before torch: GLIBCXX on this machine)
import gc
import torch
from .paths import DATE_STRING


def load_model(model_id, headroom_gib=3, verbose=True):
    """bf16 model filling the GPUs with the most free memory first (shared machine); spreads big models over GPUs."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from .paths import resolve_model
    model_id = resolve_model(model_id)
    free = gpu_free_bytes()
    usable = {i: f - headroom_gib * 2**30 for i, f in sorted(free.items(), key=lambda kv: -kv[1]) if f > (headroom_gib + 2) * 2**30}
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="sequential",
                                                 max_memory={i: f"{f // 2**20}MiB" for i, f in usable.items()}).eval()
    if verbose:
        print(f"{model_id}: {model.config.num_hidden_layers} layers, hidden {model.config.hidden_size}, on",
              ", ".join(sorted({str(p.device) for p in model.parameters()})))
    return tok, model


def gpu_free_bytes():
    """{gpu index: free bytes}, from nvidia-smi: unlike torch.cuda.mem_get_info this opens no CUDA context, which fails
    on a GPU that another user has filled. Indices follow CUDA_VISIBLE_DEVICES if it is set."""
    import os, subprocess
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    free = {int(i): int(m) * 2**20 for i, m in (l.split(",") for l in out.strip().splitlines())}
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        order = [int(x) for x in vis.split(",") if x.strip().isdigit()]
        free = {k: free[g] for k, g in enumerate(order) if g in free}
    return free


def free_model(*objs):
    for o in objs: del o
    gc.collect(); torch.cuda.empty_cache()


def input_device(model):
    return model.get_input_embeddings().weight.device


def n_layers(model):
    return model.config.num_hidden_layers


def chat_prompt(tok, user_text, date_string=DATE_STRING):
    """Chat-formatted text of a single user turn, ending where the assistant's reply starts. Thinking is off, as in the
    API calls (ALIA-40b-fc's template otherwise adds a "Reasoning is available" system turn and opens <think>; with it
    off the reply follows an empty <think></think>). Templates without the variable ignore it."""
    return tok.apply_chat_template([{"role": "user", "content": user_text}], add_generation_prompt=True, tokenize=False,
                                   date_string=date_string, enable_thinking=False)


def encode_item(tok, text, user_prompt="Digues una frase.", date_string=DATE_STRING, check=True):
    """Chat input with `text` as the assistant's reply to `user_prompt` -> (encoding, positions of the text's tokens).
    This is how concept items are read (stage 1 of probe.ipynb)."""
    msgs = [{"role": "user", "content": user_prompt}, {"role": "assistant", "content": text}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, date_string=date_string, enable_thinking=False)
    start = prompt.rindex(text); end = start + len(text)
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False, return_tensors="pt")
    offs = enc.pop("offset_mapping")[0].tolist()
    if check:   # must match the model's own template tokenization (Salamandra has no <s>, ALIA's template adds it)
        ref = tok.apply_chat_template(msgs, tokenize=True, date_string=date_string, enable_thinking=False, return_dict=True)["input_ids"]
        assert enc["input_ids"][0].tolist() == list(ref), "tokenization differs from apply_chat_template"
    return enc, [i for i, (s, e) in enumerate(offs) if s < end and e > start]
