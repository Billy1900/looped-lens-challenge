"""python analyze_pos.py eval.jsonl run_dir/evaltop.pt [dev|val] [top|logit]
Right-vote % of a single readout per position (A question mark, E end of user turn, L last
token) and visit, then pass rates of visit sets per position."""
import json, sys, collections
import torch
from transformers import AutoTokenizer

src, path = sys.argv[1:3]
split = sys.argv[3] if len(sys.argv) > 3 else "dev"
which = sys.argv[4] if len(sys.argv) > 4 else "top"
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
d = torch.load(path)
LV, top = d["visits"], d[which]
CONTROL = set(tok.all_special_ids)
_text = {}


def key_of(i):
    if i not in _text:
        t = tok.decode([i])
        _text[i] = None if i in CONTROL or (t.startswith("<|") and t.endswith("|>")) or not t.strip() else t.strip().lower()
    return _text[i]


def single(word):
    return any(len(tok(v, add_special_tokens=False)["input_ids"]) == 1 for v in (word, " " + word, word.lower(), " " + word.lower(), word.capitalize(), " " + word.capitalize()))


def vote(q, ids):
    right = {q["intermediate"].lower(), *[a.lower() for a in q.get("aliases", [])]}
    wrong = {o.lower() for o in q["options"]} - right
    seen = []
    for i in ids:
        k = key_of(i)
        if k is None or k in seen:
            continue
        seen.append(k)
        if k in right:
            return "__right__"
        if k in wrong:
            return k
        if len(seen) == 10:
            break
    return None


def passed(votes):
    tally = collections.Counter(v for v in votes if v)
    right = tally.pop("__right__", 0)
    return right > max(tally.values(), default=0)


groups = collections.defaultdict(list)
for n, line in enumerate(open(src)):
    q = json.loads(line)
    if q["split"] != split or not single(q["intermediate"]):
        continue
    fam = "arith" if q["family"].startswith("arith") else ("calendar" if q["family"].startswith(("day", "month")) else "entity")
    groups[(q["kind"], fam, q["wrapper"], "Q" if "?" in q["prompt"] else "noQ")].append((q, [[vote(q, top[n, p, k].tolist()) for k in range(len(LV))] for p in range(3)]))
print(f"{path} [{which}] split={split}; right% per visit {LV}")
for name in sorted(groups):
    g = groups[name]
    print("/".join(name), f"n={len(g)}")
    for p, label in enumerate("AEL"):
        print(f"  {label} " + " ".join(f"{round(100 * sum(v[p][k] == '__right__' for _, v in g) / len(g)):3d}" for k in range(len(LV))))
RULES = {"34-40": [34, 36, 38, 39, 40], "36-40": [36, 37, 38, 39, 40], "30-36": [30, 32, 34, 35, 36], "34-38": [34, 35, 36, 37, 38], "34-36+44-46": [34, 35, 36, 44, 45, 46], "36-46": [36, 38, 40, 42, 44, 46], "24-46x": [24, 28, 32, 36, 40, 44, 46], "34-36": [34, 35, 36], "24,34-36": [24, 34, 35, 36], "34-36,44-46": [34, 35, 36, 44, 45, 46], "43-46": [43, 44, 45, 46], "44-46": [44, 45, 46], "all17": LV}
RULES = {r: v for r, v in RULES.items() if all(x in LV for x in v)}
print("\npass rate by rule, positions A/E/L")
print("group".ljust(30) + " ".join(r.rjust(14) for r in RULES))
for name in sorted(groups):
    g = groups[name]
    cells = []
    for r, visits in RULES.items():
        ks = [LV.index(v) for v in visits]
        cells.append("/".join(f"{sum(passed([v[p][k] for k in ks]) for _, v in g) / len(g):.2f}" for p in range(3)).rjust(14))
    print(("/".join(name) + f" n={len(g)}").ljust(30) + " ".join(cells))
