"""Compare whole rules (position x visits x tokens kept) by pass rate, on one split.

    python analyze_rules.py eval.jsonl evaldata dev

Only questions whose intermediate is a single token are scored: the scored sets' are.
"""
import json, sys, collections, itertools
import torch
from transformers import AutoTokenizer

src, dst, split = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
data = torch.load(f"{dst}/tops.pt")
qs = [json.loads(l) for l in open(src)]
CONTROL = set(tok.all_special_ids)
_text = {}


def key_of(i):
    if i not in _text:
        t = tok.decode([i])
        _text[i] = None if i in CONTROL or (t.startswith("<|") and t.endswith("|>")) or not t.strip() else t.strip().lower()
    return _text[i]


def single(word):
    return any(len(tok(v, add_special_tokens=False)["input_ids"]) == 1 for v in (word, " " + word, word.lower(), " " + word.lower(), word.capitalize(), " " + word.capitalize()))


def vote(q, ids, keep):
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
        if len(seen) == keep:
            break
    return None


def passes(q, top, position, visits, keep=10):
    tally = collections.Counter(v for v in (vote(q, top[position, visit].tolist(), keep) for visit in visits) if v)
    right = tally.pop("__right__", 0)
    return right > max(tally.values(), default=0)


rows = [(q, m, t) for q, m, t in zip(qs, data["meta"], data["top"]) if q["split"] == split and single(q["intermediate"])]
print(f"split={split}: {len(rows)} single-token questions")
groups = collections.defaultdict(list)
for q, m, t in rows:
    fam = "arith" if q["family"].startswith("arith") else "other"
    groups[(q["kind"], fam, q["wrapper"], "Q" if m["qmark"] is not None else "noQ")].append((q, m, t))
names = sorted(groups)
POS = {"qmark": lambda m: m["qmark"] if m["qmark"] is not None else m["length"] - 1, "last": lambda m: m["length"] - 1, "lasttext": lambda m: m["qmark"] if m["qmark"] is not None else m["last_text"]}
VISITSETS = [[44, 45, 46, 47], [24, 36, 43, 44, 45, 46], [43, 44, 45, 46], [44, 45, 46], [45, 46], [46], [45], [44], [36, 44, 45, 46], [44, 46], [43, 44, 45, 46, 47], [45, 46, 47]]
print("columns:", " | ".join("/".join(n) + f" n={len(groups[n])}" for n in names))
for pos, where in POS.items():
    for visits in VISITSETS:
        for keep in (10, 5, 3):
            cells = [sum(passes(q, t, where(m), visits, keep) for q, m, t in groups[n]) / len(groups[n]) for n in names]
            print(f"{pos:8s} {str(visits):26s} keep={keep:2d}  " + "  ".join(f"{c:.2f}" for c in cells))
