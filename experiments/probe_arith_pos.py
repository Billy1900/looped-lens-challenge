"""Where is the first-step value of a two-step sum linearly readable? (chat prompts from gen_arith_int.py)

    CUDA_VISIBLE_DEVICES=<gpu> python probe_arith_pos.py arith_train.pt arithpos [n_prompts]

Candidate positions, all definable from punctuation or the chat template:
  paren   the first ")"                     after   the token after it
  endx    the last token of the expression (before the first sentence end)
  stop    the first sentence-ending token after the expression (".", "?" or end of user turn)
  E       <|end_message|> closing the user turn       L   the last token
For each (position, visit) a linear classifier over the 100 values is fitted on 85% of the
prompts and its accuracy on the other 15% printed. States are saved for training a lens.
"""
import os, sys, time, collections
import torch
import torch.nn.functional as F
from nnsight import TransformersModel

src, dst = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 12000
os.makedirs(dst, exist_ok=True)
VISITS = [24, 28, 32, 34, 36, 38, 40, 42, 43, 44, 45, 46]
POS = ["paren", "after", "endx", "stop", "E", "L"]
items = torch.load(src)[:N]
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
cfg = hf.config.text_config
start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
looped = end - start
lm = hf.model.language_model
END = tok.convert_tokens_to_ids("<|end_message|>"); CT = tok.convert_tokens_to_ids("<|content_text|>")
text_of = {}


def positions(ids):
    user = max(i for i, t in enumerate(ids) if t == CT) + 1
    last = len(ids) - 1
    e = max(i for i, t in enumerate(ids) if t == END)
    paren = stop = None
    for i in range(user, e):
        t = text_of.setdefault(ids[i], tok.decode([ids[i]]))
        if paren is None and ")" in t:
            paren = i
        if paren is not None and stop is None and i > paren and (t.strip() in (".", "?") or t.strip().endswith((".", "?")) and not any(c.isdigit() for c in t)):
            stop = i
    if paren is None:
        return None
    if stop is None:
        stop = e
    return [paren, min(paren + 1, e), stop - 1, stop, e, last]


calls, states = {}, {}


def make_hook(i):
    def hook(module, args, kwargs):
        c = calls.get(i, 0); calls[i] = c + 1
        visit = i if i < start else (i + c * looped if i < end else i + looped * (passes - 1))
        if visit in VISITS: states[visit] = args[0]
    return hook


for i, layer in enumerate(lm.layers):
    layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
rows = [(n, it["ids"], positions(it["ids"])) for n, it in enumerate(items)]
rows = [r for r in rows if r[2] is not None]
by_len = collections.defaultdict(list)
for r in rows:
    by_len[len(r[1])].append(r)
batches = [g[i : i + 64] for _, g in sorted(by_len.items()) for i in range(0, len(g), 64)]
acts = torch.empty(len(rows), len(POS), len(VISITS), cfg.hidden_size, dtype=torch.float16)
value = torch.empty(len(rows), dtype=torch.long); label = torch.empty(len(rows), dtype=torch.long)
k, t0 = 0, time.time()
with torch.no_grad():
    for batch in batches:
        ids = torch.tensor([r[1] for r in batch], device="cuda:0"); pos = torch.tensor([r[2] for r in batch], device="cuda:0")
        calls.clear(); states.clear()
        hf(input_ids=ids, attention_mask=torch.ones_like(ids))
        rowsel = torch.arange(len(batch), device="cuda:0")[:, None]
        acts[k : k + len(batch)] = torch.stack([states[v][rowsel, pos] for v in VISITS], 2).to(torch.float16).cpu()
        for j, r in enumerate(batch):
            value[k + j] = int(items[r[0]]["word"]); label[k + j] = items[r[0]]["label"]
        k += len(batch)
print("collected", len(rows), round(time.time() - t0), "s; example positions:", [tok.decode([rows[0][1][p]]) for p in rows[0][2]], flush=True)
torch.save({"acts": acts, "value": value, "label": label, "visits": VISITS, "positions": POS}, f"{dst}/train.pt")
n_tr = int(0.85 * len(rows)); perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))
tr, te = perm[:n_tr], perm[n_tr:]
print("held-out accuracy of a linear classifier over the 100 values (chance 0.01); rows = position, columns = visit", VISITS)
for p, pname in enumerate(POS):
    cells = []
    for v in range(len(VISITS)):
        x = acts[:, p, v].float().cuda(); x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
        y = value.cuda()
        W = torch.zeros(cfg.hidden_size, 100, device="cuda", requires_grad=True); b = torch.zeros(100, device="cuda", requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=3e-3, weight_decay=1e-4)
        for step in range(300):
            idx = tr[torch.randint(0, n_tr, (1024,))].cuda()
            opt.zero_grad(); F.cross_entropy(x[idx] @ W + b, y[idx]).backward(); opt.step()
        with torch.no_grad():
            cells.append(f"{((x[te.cuda()] @ W + b).argmax(-1) == y[te.cuda()]).float().mean().item():.2f}")
    print(f"  {pname:6s} " + " ".join(cells), flush=True)
print("done")
