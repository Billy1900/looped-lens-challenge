"""Where (token position, visit) does a readout name the intermediate? Diagnostic on item files.
    CUDA_VISIBLE_DEVICES=<gpu> python scan_bank.py jlens/merged.pt name items.pt [name items.pt ...]
Per set: right-vote % by position counted back from the last token and by visit, for the logit
lens and the J-lens; plus a few example readouts at the last token."""
import sys, collections
import torch
from nnsight import TransformersModel

jpath = sys.argv[1]
sets = [sys.argv[i : i + 2] for i in range(2, len(sys.argv), 2)]
import os
if os.environ.get("SPLIT"):
    room = {i: f"{torch.cuda.mem_get_info(i)[0] // 2**30 - 9}GiB" for i in range(torch.cuda.device_count())}
    model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map="auto", max_memory=room, dispatch=True)
else:
    model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
cfg = hf.config.text_config
start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
looped = end - start
lm = hf.model.language_model
VIS = [24, 30, 32, 34, 36, 40, 43, 44, 45, 46]
HD = None
J = {v: torch.load(jpath)["J"][v].float() for v in VIS}
calls, states = {}, {}


def make_hook(i):
    def hook(module, args, kwargs):
        c = calls.get(i, 0); calls[i] = c + 1
        visit = i if i < start else (i + c * looped if i < end else i + looped * (passes - 1))
        if visit in VIS: states[visit] = args[0][0]
    return hook


for i, layer in enumerate(lm.layers):
    layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
CONTROL = set(tok.all_special_ids); _key = {}


def key(i):
    if i not in _key:
        t = tok.decode([i]); _key[i] = None if i in CONTROL or not t.strip() else t.strip().lower()
    return _key[i]


def vote(item, ids):
    right = {item["word"].lower(), *[a.lower() for a in item.get("aliases", [])]}
    wrong = {o.lower() for o in item["options"]} - right
    seen = []
    for i in ids:
        k = key(i)
        if k is None or k in seen: continue
        seen.append(k)
        if k in right: return 1
        if k in wrong: return -1
        if len(seen) == 10: break
    return 0


BACK = 14
for name, path in sets:
    items = torch.load(path)
    hit = {kind: torch.zeros(BACK, len(VIS)) for kind in ("logit", "J")}
    n_at = torch.zeros(BACK)
    oracle = collections.Counter()
    single = sum(len(tok(" " + it["word"], add_special_tokens=False)["input_ids"]) == 1 or len(tok(it["word"], add_special_tokens=False)["input_ids"]) == 1 for it in items)
    print(f"\n=== {name} n={len(items)}; gold is one token for {single}")
    with torch.no_grad():
        for n, it in enumerate(items):
            ids = torch.tensor([it["ids"]], device="cuda:0")
            calls.clear(); states.clear()
            hf(input_ids=ids, attention_mask=torch.ones_like(ids))
            L = ids.shape[1]
            anyhit = {"logit": False, "J": False}
            for vi, v in enumerate(VIS):
                nd, hd = lm.norm.weight.device, hf.lm_head.weight.device
                h = states[v].float().to(nd)
                read = lambda y: hf.lm_head(lm.norm(y).to(hd, hf.lm_head.weight.dtype)).float().topk(20).indices.cpu()
                tops = {"logit": read(h), "J": read(h @ J[v].to(nd).T)}
                for kind, top in tops.items():
                    for back in range(1, min(BACK, L) + 1):
                        r = vote(it, top[L - back].tolist()) > 0
                        hit[kind][back - 1, vi] += r
                        anyhit[kind] |= r
                    if n < 4 and v in (36, 44):
                        print(f"   {it['text'][-50:]!r} -> {it['word']} | {kind} v{v} last: {[tok.decode([t]) for t in top[L - 1][:7].tolist()]}")
            for back in range(1, min(BACK, L) + 1):
                n_at[back - 1] += 1
            for kind in anyhit: oracle[kind] += anyhit[kind]
    print("  any position/visit names it:", {k: round(v / len(items), 2) for k, v in oracle.items()}, "| visits", VIS)
    for kind in ("logit", "J"):
        for back in range(BACK):
            if n_at[back] and hit[kind][back].max() / n_at[back] >= 0.08:
                print(f"  {kind:5s} -{back + 1:<2d} " + " ".join(f"{round(100 * (x / n_at[back]).item()):3d}" for x in hit[kind][back]))
