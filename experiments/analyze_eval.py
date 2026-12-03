"""Score position and visit rules on the collected eval set, the way the leaderboard scores.

    python analyze_eval.py eval.jsonl evaldata [dev|val|all]

A token names an option only if it equals it (ignoring case and surrounding space), which is
stricter than the leaderboard's judge: that one also accepts inflections and translations.
"""
import json, sys, collections
import torch
from transformers import AutoTokenizer

src, dst = sys.argv[1:3]
split = sys.argv[3] if len(sys.argv) > 3 else "dev"
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
data = torch.load(f"{dst}/tops.pt")
qs = [json.loads(l) for l in open(src)][: len(data["meta"])]
CONTROL = set(tok.all_special_ids)
_text = {}


def text(i):
    if i not in _text:
        _text[i] = tok.decode([i])
    return _text[i]


def clean(ids, top=10):
    kept, seen = [], set()
    for i in ids:
        t = text(i)
        key = t.strip().lower()
        if i in CONTROL or (t.startswith("<|") and t.endswith("|>")) or not key or key in seen:
            continue
        seen.add(key)
        kept.append(key)
        if len(kept) == top:
            break
    return kept


def vote(q, ids, top=10):
    """+1 the readout votes for the intermediate, -1 for another option, 0 for none."""
    right = {q["intermediate"].lower(), *[a.lower() for a in q.get("aliases", [])]}
    wrong = {o.lower() for o in q["options"]} - right
    for key in clean(ids, top):
        if key in right:
            return 1, key
        if key in wrong:
            return -1, key
    return 0, None


def passes(q, top, position, visits, keep=10):
    tally = collections.Counter()
    for v in visits:
        s, key = vote(q, top[position, v].tolist(), keep)
        if s:
            tally["__right__" if s > 0 else key] += 1
    right = tally.pop("__right__", 0)
    return right > max(tally.values(), default=0)


def has_qmark(m):
    return m["qmark"] is not None


def baseline(q, m, top):
    if has_qmark(m):
        return passes(q, top, m["qmark"], [44, 45, 46, 47])
    return passes(q, top, m["length"] - 1, [24, 36, 43, 44, 45, 46])


rows = [(q, m, t) for q, m, t in zip(qs, data["meta"], data["top"]) if split == "all" or q["split"] == split]
print(f"split={split}: {len(rows)} questions\n")


def table(title, key, score):
    cells = collections.defaultdict(list)
    for q, m, t in rows:
        cells[key(q, m)].append(score(q, m, t))
    print(title)
    for k in sorted(cells):
        v = cells[k]
        print(f"  {str(k):58s} n={len(v):4d}  {sum(v) / len(v):.2f}")
    print()


form = lambda m: "question" if has_qmark(m) else "no-qmark"
table("1. Submitted rule, pass rate by kind / wrapper / form", lambda q, m: (q["kind"], q["wrapper"], form(m)), baseline)
table("2. Submitted rule, pass rate by family (all wrappers and forms)", lambda q, m: (q["kind"], q["family"]), baseline)
table("3. Submitted rule by family, questions only", lambda q, m: (q["kind"], q["family"], form(m)), baseline)

# The model's own next token, chat prompts only: does it know the answer?
def own(q, m, t, i=[0]):
    return 0


nxt = {m["id"]: n for m, n in zip(data["meta"], data["nxt"].tolist())}
table("4. The model's own first answer token names the intermediate (chat prompts)", lambda q, m: (q["kind"], q["family"]) if q["wrapper"] == "chat" else ("~raw", ""), lambda q, m, t: vote(q, nxt[m["id"]][:3], 3)[0] > 0)

# One readout alone: how often it votes right, wrong, or not at all, per position and visit.
VISITS = [24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
print("5. A single readout's vote: right/wrong (the rest abstain), by position and visit")
for kind in ("answer", "hidden"):
    for wrapper in ("chat", "raw"):
        for fm in ("question", "no-qmark"):
            sub = [(q, m, t) for q, m, t in rows if q["kind"] == kind and q["wrapper"] == wrapper and form(m) == fm and not q["family"].startswith("arith")]
            if not sub:
                continue
            print(f"  {kind} / {wrapper} / {fm} (no arithmetic), n={len(sub)}")
            positions = {"qmark": lambda m: m["qmark"], "last_text": lambda m: m["last_text"], "last": lambda m: m["length"] - 1}
            for name, where in positions.items():
                if name == "qmark" and fm != "question":
                    continue
                if name == "last_text" and wrapper == "raw":
                    continue
                line = []
                for v in VISITS:
                    votes = [vote(q, t[where(m), v].tolist())[0] for q, m, t in sub]
                    line.append(f"{v}:{sum(x > 0 for x in votes) / len(votes):.2f}/{sum(x < 0 for x in votes) / len(votes):.2f}")
                print(f"    {name:9s} " + "  ".join(line))
print()
print("6. Arithmetic, single readout right/wrong at the last token and the question mark")
for family in ("arith", "arith_two"):
    for wrapper in ("chat", "raw"):
        sub = [(q, m, t) for q, m, t in rows if q["family"] == family and q["wrapper"] == wrapper]
        for name in ("qmark", "last"):
            use = [(q, m, t) for q, m, t in sub if name == "last" or has_qmark(m)]
            if not use:
                continue
            line = []
            for v in VISITS:
                votes = [vote(q, t[m["qmark"] if name == "qmark" else m["length"] - 1, v].tolist())[0] for q, m, t in use]
                line.append(f"{v}:{sum(x > 0 for x in votes) / len(votes):.2f}/{sum(x < 0 for x in votes) / len(votes):.2f}")
            print(f"  {family:9s} {wrapper:4s} {name:5s} n={len(use):3d} " + "  ".join(line))
