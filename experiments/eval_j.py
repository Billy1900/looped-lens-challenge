"""Score the fitted J-lens per visit, next to the logit lens, on labelled item sets.

    CUDA_VISIBLE_DEVICES=<gpu> python eval_j.py head.pt out_lens.pt name items.pt acts.pt [...]

Reads every jlens/s*.pt shard and merges them (n-weighted). For each set it prints, per visit,
the share of single readouts that name the right option / a wrong one, for:
  logit   unembed(norm(h))
  J       unembed(norm(J h))             J averaged over all fitted prompts
  Jw      the same with J from the encyclopedia prompts only
  Jcos    (W_U J h) / |J^T W_U[t]|        the magnitude-free readout
and saves the merged J (float16) to out_lens.pt.
"""
import glob, sys, collections
import torch
from transformers import AutoTokenizer

head_path, out_path = sys.argv[1:3]
sets = [sys.argv[i : i + 3] for i in range(3, len(sys.argv), 3)]
dev = "cuda:0"
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
head = torch.load(head_path)
V = head["visits"]
U = head["unembed"].float().to(dev); gamma, eps = head["norm"].to(dev), head["eps"]
shards = [torch.load(p) for p in sorted(glob.glob("jlens/s*.pt"))]
count = collections.Counter()
for s in shards:
    count.update(s["count"])
print("prompts fitted:", dict(count), flush=True)
J = {}
for kind in ("wiki", "chat"):
    for v in shards[0]["sources"]:
        J[(kind, v)] = sum(s["sum"][kind][v] for s in shards)
Jall = {v: (J[("wiki", v)] + J[("chat", v)]) / max(1, count["wiki"] + count["chat"]) for v in shards[0]["sources"]}
Jwiki = {v: J[("wiki", v)] / max(1, count["wiki"]) for v in shards[0]["sources"]}
torch.save({"visits": sorted(Jall), "J": {v: Jall[v].half() for v in Jall}, "Jwiki": {v: Jwiki[v].half() for v in Jwiki}, "count": dict(count)}, out_path)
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


def unembed(y):
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y @ U.T


SHOW = [v for v in V if v % 2 == 0 or v in (29, 43, 45)]
for name, items_path, acts_path in sets:
    items, acts = torch.load(items_path), torch.load(acts_path)["acts"]
    print(f"\n{name} n={len(items)}  right/wrong % per visit {SHOW}")
    lines = collections.defaultdict(list)
    with torch.no_grad():
        for v in SHOW:
            k = V.index(v)
            h = acts[:, k].float().to(dev)
            Ja, Jw = Jall[v].to(dev), Jwiki[v].to(dev)
            denom = (U @ Ja).norm(dim=1).clamp_min(1e-9)
            for label, scores in (("logit", unembed(h)), ("J    ", unembed(h @ Ja.T)), ("Jw   ", unembed(h @ Jw.T)), ("Jcos ", (h @ Ja.T) @ U.T / denom)):
                top = scores.topk(20).indices.cpu()
                votes = [vote(it, top[n].tolist()) for n, it in enumerate(items)]
                lines[label].append(f"{round(100 * sum(x > 0 for x in votes) / len(votes)):3d}/{round(100 * sum(x < 0 for x in votes) / len(votes)):<2d}")
    for label, cells in lines.items():
        print(f"  {label} " + " ".join(cells), flush=True)
