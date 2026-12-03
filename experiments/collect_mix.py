"""The logit lens on the MIXED state: at each visit, the model's own final block mix
(language_model.final_input) applied to what that layer receives (block states + the block in
progress), then the final norm and unembedding. Compared with the plain logit lens on the
block in progress alone.

    CUDA_VISIBLE_DEVICES=<gpu> python collect_mix.py out_dir name items.pt [name items.pt ...]

Inkling 2 Mini has no single residual stream: `hidden_states` between layers is only the
6-layer block in progress, and earlier blocks live in `block_states`. Saves the mixed states
(float16 [N, 42 visits 6..47, hidden]) at the last token, and prints per visit the share of
single readouts naming the right option / a wrong one (fragments of 4+ letters count).
"""
import os, sys, collections
import torch
from nnsight import TransformersModel

out_dir = sys.argv[1]
sets = [sys.argv[i : i + 2] for i in range(2, len(sys.argv), 2)]
os.makedirs(out_dir, exist_ok=True)
VISITS = list(range(6, 48))
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
cfg = hf.config.text_config
start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
looped = end - start
lm = hf.model.language_model
calls, raw, mixed = {}, {}, {}


def make_hook(i):
    def hook(module, args, kwargs):
        c = calls.get(i, 0); calls[i] = c + 1
        visit = i if i < start else (i + c * looped if i < end else i + looped * (passes - 1))
        if visit in VISITS:
            h, blocks = args[0][:, -1:], args[1][:, -1:]
            raw[visit] = h[:, 0]
            mixed[visit] = lm.final_input(blocks, h)[0][:, 0]
    return hook


for i, layer in enumerate(lm.layers):
    layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
CONTROL = set(tok.all_special_ids); _key = {}


def key(i):
    if i not in _key:
        t = tok.decode([i]); _key[i] = None if i in CONTROL or (t.startswith("<|") and t.endswith("|>")) or not t.strip() else t.strip().lower()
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
        if len(k) >= 4:
            starts = [o for o in right | wrong if o.startswith(k)]
            if len(starts) == 1: return 1 if starts[0] in right else -1
        if len(seen) == 10: break
    return 0


def read(h):
    return hf.lm_head(lm.norm(h.to(lm.norm.weight.device)).to(hf.lm_head.weight.dtype)).float().topk(20).indices.cpu()


SHOW = [12, 18, 24, 26, 28, 30, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]
for name, path in sets:
    items = torch.load(path)
    acts = torch.empty(len(items), len(VISITS), cfg.hidden_size, dtype=torch.float16)
    votes = {kind: collections.defaultdict(list) for kind in ("raw", "mixed")}
    by_len = collections.defaultdict(list)
    for n, it in enumerate(items): by_len[len(it["ids"])].append(n)
    with torch.no_grad():
        for L, idxs in sorted(by_len.items()):
            for s in range(0, len(idxs), 48):
                batch = idxs[s : s + 48]
                ids = torch.tensor([items[n]["ids"] for n in batch], device="cuda:0")
                calls.clear(); raw.clear(); mixed.clear()
                hf(input_ids=ids, attention_mask=torch.ones_like(ids))
                acts[batch] = torch.stack([mixed[v] for v in VISITS], 1).to(torch.float16).cpu()
                for v in SHOW:
                    for kind, src in (("raw", raw), ("mixed", mixed)):
                        top = read(src[v])
                        for j, n in enumerate(batch):
                            votes[kind][v].append(vote(items[n], top[j].tolist()))
                if s == 0 and L == sorted(by_len)[0]:
                    n = batch[0]
                    for v in (34, 38, 40, 44):
                        print(f"   e.g. {items[n]['text'][-45:]!r} -> {items[n]['word']} | v{v} raw {[tok.decode([t]) for t in read(raw[v])[0][:5].tolist()]} | mixed {[tok.decode([t]) for t in read(mixed[v])[0][:5].tolist()]}")
    torch.save({"acts": acts, "visits": VISITS}, f"{out_dir}/{name}.pt")
    print(f"{name} n={len(items)}  right/wrong % per visit {SHOW}")
    for kind in ("raw", "mixed"):
        print(f"  {kind:5s} " + " ".join(f"{round(100 * sum(x > 0 for x in votes[kind][v]) / len(items)):3d}/{round(100 * sum(x < 0 for x in votes[kind][v]) / len(items)):<2d}" for v in SHOW), flush=True)
print("done")
