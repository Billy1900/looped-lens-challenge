"""Where is the intermediate readable with the plain logit lens? Plain-text eval prompts,
every token position (counted back from the last) and visit. python scan_pos.py eval.jsonl evaldata"""
import json, sys, collections
import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
data = torch.load(f"{sys.argv[2]}/tops.pt")
qs = [json.loads(l) for l in open(sys.argv[1])]
CONTROL = set(tok.all_special_ids)
_t = {}


def key(i):
    if i not in _t:
        t = tok.decode([i]); _t[i] = None if i in CONTROL or not t.strip() else t.strip().lower()
    return _t[i]


def vote(q, ids):
    right = {q["intermediate"].lower(), *[a.lower() for a in q.get("aliases", [])]}
    wrong = {o.lower() for o in q["options"]} - right
    seen = []
    for i in ids:
        k = key(i)
        if k is None or k in seen: continue
        seen.append(k)
        if k in right: return 1
        if k in wrong: return -1
        if len(seen) == 10: break
    return 0


VIS = [24, 34, 36, 40, 43, 44, 45, 46, 47]
groups = collections.defaultdict(list)
for q, m, t in zip(qs, data["meta"], data["top"]):
    if q["wrapper"] == "raw" and q["kind"] == "hidden":
        groups[(q["family"].split("_")[0] if not q["family"].startswith(("day", "month")) else "calendar", q["template"])].append((q, t))
for name in sorted(groups):
    g = groups[name]
    q0 = g[0][0]
    toks = [tok.decode([i]) for i in tok(q0["prompt"], add_special_tokens=False)["input_ids"]]
    print(f"\n{name} n={len(g)}  e.g. {q0['prompt']!r} -> {q0['intermediate']}   last tokens: {toks[-7:]}")
    for back in range(1, 8):
        cells = []
        for v in VIS:
            votes = [vote(q, t[t.shape[0] - back, v].tolist()) for q, t in g if t.shape[0] >= back]
            cells.append(f"{round(100 * sum(x > 0 for x in votes) / len(votes)):3d}/{round(100 * sum(x < 0 for x in votes) / len(votes)):<2d}")
        print(f"  -{back}: " + " ".join(cells))
print("visits:", VIS)
