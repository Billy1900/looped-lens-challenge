"""Pass rates of whole plans that mix the trained lens and the logit lens across visits.

    CUDA_VISIBLE_DEVICES=<gpu> python eval_mix.py head.pt run_dir/lens.pt name items.pt acts.pt [name items.pt acts.pt ...]

A plan is a list of visit+kind: T = trained lens, L = logit lens, E = their probabilities
averaged on that visit. One readout per visit; a question passes when the right option has more
votes than any other option.
"""
import sys, collections
import torch
from transformers import AutoTokenizer

head_path, lens_path = sys.argv[1:3]
sets = [sys.argv[i : i + 3] for i in range(3, len(sys.argv), 3)]
dev = "cuda:0"
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
head, lens = torch.load(head_path), torch.load(lens_path)
V = head["visits"]
U = head["unembed"].float().to(dev); gamma, eps, cap = head["norm"].to(dev), head["eps"], head["softcap"]
PLANS = {
    "T24,29,30,32,34,36 L43-46": "T24 T29 T30 T32 T34 T36 L43 L44 L45 L46",
    "T24,30,32,36 L43-46": "T24 T30 T32 T36 L43 L44 L45 L46",
    "T24,29,30,32,34,36 E43-46": "T24 T29 T30 T32 T34 T36 E43 E44 E45 E46",
    "T30,32,36 E43-46": "T30 T32 T36 E43 E44 E45 E46",
    "T24,30,36 T44 L43,45,46": "T24 T30 T36 L43 T44 L45 L46",
    "T30,36 L43-46": "T30 T36 L43 L44 L45 L46",
    "T30 L43-46": "T30 L43 L44 L45 L46",
    "T24,29,30,32,33,34,36": "T24 T29 T30 T32 T33 T34 T36",
    "T all10": "T24 T29 T30 T32 T34 T36 T43 T44 T45 T46",
    "L24,36,43-46 (now)": "L24 L36 L43 L44 L45 L46",
    "E24,29,30,32,34,36,43-46": "E24 E29 E30 E32 E34 E36 E43 E44 E45 E46",
}
import os
LENIENT = bool(os.environ.get("LENIENT"))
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
        if k in right: return "__right__"
        if k in wrong: return k
        if LENIENT and len(k) >= 4:  # as the leaderboard's judge: a fragment that can only start one option
            starts = [o for o in right | wrong if o.startswith(k)]
            if len(starts) == 1:
                return "__right__" if starts[0] in right else starts[0]
        if len(seen) == 10: break
    return None


def probs(y):
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return (torch.tanh(y @ U.T / cap) * cap).softmax(-1)


need = sorted({(p[0], int(p[1:])) for plan in PLANS.values() for p in plan.split()})
print("plan".ljust(30) + " ".join(s[0].rjust(12) for s in sets))
table = collections.defaultdict(dict)
for name, items_path, acts_path in sets:
    items, acts = torch.load(items_path), torch.load(acts_path)["acts"]
    votes = {}
    with torch.no_grad():
        for kind, v in need:
            k = V.index(v)
            W, b = lens["W"][k].float().to(dev), lens["b"][k].float().to(dev)
            tops = []
            for i in range(0, acts.shape[0], 128):
                h = acts[i : i + 128, k].float().to(dev)
                x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
                pt, pl = probs(x @ W.T + b), probs(h)
                p = pt if kind == "T" else pl if kind == "L" else 0.5 * (pt + pl)
                tops.append(p.topk(20).indices.cpu())
            top = torch.cat(tops)
            votes[(kind, v)] = [vote(it, top[n].tolist()) for n, it in enumerate(items)]
    for pname, plan in PLANS.items():
        keys = [(p[0], int(p[1:])) for p in plan.split()]
        ok = 0
        for n in range(len(items)):
            tally = collections.Counter(votes[k][n] for k in keys if votes[k][n])
            right = tally.pop("__right__", 0)
            ok += right > max(tally.values(), default=0)
        table[pname][name] = ok / len(items)
for pname in PLANS:
    print(pname.ljust(30) + " ".join(f"{table[pname][s[0]]:.2f}".rjust(12) for s in sets))
