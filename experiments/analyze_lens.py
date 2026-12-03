"""Score a trained lens on the eval set: python analyze_lens.py eval.jsonl evaldata run_dir/evaltop_N.pt [dev|val]

Per group and visit, how often a single readout votes right / wrong (in percent), at the two
saved positions: A = last question mark, or the last text token when there is none; L = the
last token. Then pass rates of a few whole rules. `logit` rows are the plain logit lens.
"""
import json, sys, collections
import torch
from transformers import AutoTokenizer

src, dst, lens_path = sys.argv[1:4]
split = sys.argv[4] if len(sys.argv) > 4 else "dev"
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
data = torch.load(f"{dst}/tops.pt")
lens = torch.load(lens_path)
LV = lens["visits"]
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


def vote(q, ids, keep=10):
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


def passed(votes):
    tally = collections.Counter(v for v in votes if v)
    right = tally.pop("__right__", 0)
    return right > max(tally.values(), default=0)


rows = []
for n, (q, m, t) in enumerate(zip(qs, data["meta"], data["top"])):
    if q["split"] == split and single(q["intermediate"]):
        rows.append((q, m, t, lens["top"][n]))
groups = collections.defaultdict(list)
for r in rows:
    q, m = r[0], r[1]
    groups[(q["kind"], "arith" if q["family"].startswith("arith") else "other", q["wrapper"], "Q" if m["qmark"] is not None else "noQ")].append(r)
SHOW = [v for v in (24, 28, 30, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46) if v in LV]
print(f"{lens_path} split={split} n={len(rows)}; cells are right/wrong % of single readouts; visits: {SHOW}")
for name in sorted(groups):
    g = groups[name]
    print("/".join(name), f"n={len(g)}")
    for label, p in (("A", 0), ("L", 1)):
        if label == "A" and name[2] == "raw" and name[3] == "noQ":
            continue  # same position as L
        cells = []
        for v in SHOW:
            votes = [vote(q, lt[p, LV.index(v)].tolist()) for q, m, t, lt in g]
            cells.append(f"{round(100 * sum(x == '__right__' for x in votes) / len(g)):3d}/{round(100 * sum(x not in (None, '__right__') for x in votes) / len(g)):<2d}")
        print(f"  tuned {label} " + " ".join(cells))
        cells = []
        for v in SHOW:
            votes = [vote(q, t[m["pos_a"] if p == 0 else m["length"] - 1, v].tolist()) for q, m, t, lt in g]
            cells.append(f"{round(100 * sum(x == '__right__' for x in votes) / len(g)):3d}/{round(100 * sum(x not in (None, '__right__') for x in votes) / len(g)):<2d}")
        print(f"  logit {label} " + " ".join(cells))
RULES = {"34-40": [34, 36, 38, 39, 40], "36-40": [36, 37, 38, 39, 40], "38-42": [38, 39, 40, 41, 42], "40-46": [40, 42, 44, 45, 46], "34-46": [34, 36, 38, 40, 42, 44, 45, 46], "44-46": [44, 45, 46]}
print("\npass rates of whole rules (tuned lens), position A then L:")
print("group".ljust(28) + " ".join(f"{r:>11s}" for r in RULES))
total = {(r, p): 0 for r in RULES for p in (0, 1)}
for name in sorted(groups):
    g = groups[name]
    cells = []
    for r, visits in RULES.items():
        pair = []
        for p in (0, 1):
            ok = sum(passed([vote(q, lt[p, LV.index(v)].tolist()) for v in visits]) for q, m, t, lt in g)
            total[(r, p)] += ok
            pair.append(f"{ok / len(g):.2f}")
        cells.append("/".join(pair).rjust(11))
    print("/".join(name).ljust(28) + " ".join(cells))
print("ALL".ljust(28) + " ".join(f"{total[(r, 0)] / len(rows):.2f}/{total[(r, 1)] / len(rows):.2f}".rjust(11) for r in RULES))
