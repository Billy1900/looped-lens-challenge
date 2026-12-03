"""Chat one-word questions from the public bank, read at the last token at visits 43-46:
logit lens, the affine translator (runP4) and the one with a nonlinear residual (runM).
    CUDA_VISIBLE_DEVICES=<gpu> python eval_chat_bank.py fam [fam ...]"""
import sys, collections, torch
import torch.nn.functional as F
from transformers import AutoTokenizer
dev = "cuda:0"
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
head = torch.load("typodata/head.pt"); ALLV = head["visits"]
U = head["unembed"].float().to(dev); gamma, eps, cap = head["norm"].to(dev), head["eps"], head["softcap"]
import os
A = torch.load(os.environ.get("AFF", "runP4/lens.pt")); M = torch.load("runM/lens.pt")
PV = [43, 44, 45, 46]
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
        if k in right: return "__right__"
        if k in wrong: return k
        if len(seen) == 10: break
    return None
def out(y):
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return torch.tanh(y @ U.T / cap) * cap
tot = collections.defaultdict(lambda: [0, 0])
for fam in sys.argv[1:]:
    items, acts = torch.load(f"diag_{fam}.pt"), torch.load(f"diagdata/{fam}.pt")["acts"]
    votes = collections.defaultdict(list)
    with torch.no_grad():
        for v in PV:
            h = acts[:, ALLV.index(v)].float().to(dev)
            x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
            ka, km = A["visits"].index(v), M["visits"].index(v)
            Wa, ba = A["W"][0, ka].float().to(dev), A["b"][0, ka].float().to(dev)
            Wm, bm = M["W"][km].float().to(dev), M["b"][km].float().to(dev)
            mlp = F.gelu(x @ M["V1"][km].float().to(dev).T + M["c1"][km].float().to(dev)) @ M["V2"][km].float().to(dev).T
            pa, pm = out(x @ Wa.T + ba).softmax(-1), out(x @ Wm.T + bm + mlp).softmax(-1)
            for name, p in (("logit", out(h).softmax(-1)), ("affine", pa), ("mlp", pm), ("affine+mlp", 0.5 * (pa + pm))):
                top = p.topk(20).indices.cpu()
                votes[name].append([vote(it, top[n].tolist()) for n, it in enumerate(items)])
    line = []
    for name, per in votes.items():
        ok = 0
        for n in range(len(items)):
            tally = collections.Counter(v[n] for v in per if v[n]); r = tally.pop("__right__", 0)
            ok += r > max(tally.values(), default=0)
        tot[name][0] += ok; tot[name][1] += len(items)
        line.append(f"{name} {ok}/{len(items)}")
    print(fam.ljust(26), " | ".join(line))
print("ALL".ljust(26), " | ".join(f"{k} {a}/{b} = {a / b:.2f}" for k, (a, b) in tot.items()))
