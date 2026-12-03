"""Questions of our own in the leaderboard's format, to run the entry on NDIF before submitting.

    python make_check.py build out_dir per_family file.pt [file.pt ...]   -> out_dir/questions.jsonl, out_dir/answers.json
    python make_check.py score out_dir readouts.jsonl

`score` applies the challenge's voting rule with exact matching (and unambiguous starts of four
or more letters, which the leaderboard's judge accepts)."""
import collections, json, os, random, sys
import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
mode, out_dir = sys.argv[1:3]
if mode == "build":
    rng = random.Random(0); n = int(sys.argv[3]); qs, answers = [], {}
    for path in sys.argv[4:]:
        fam = os.path.basename(path).replace(".pt", "")
        items = torch.load(path); rng.shuffle(items); kept = 0
        for it in items:
            ids = it.get("ids") or tok(it["text"], add_special_tokens=False)["input_ids"]
            text = tok.decode(ids)
            if tok(text, add_special_tokens=False)["input_ids"] != ids or len(ids) > 110: continue
            qid = f"{fam}-{kept:03d}"
            qs.append({"id": qid, "model_input": text, "read_position": len(ids) - 1, "read_token": tok.decode([ids[-1]])})
            answers[qid] = {"family": fam, "word": it["word"], "aliases": it.get("aliases", []), "options": [str(o) for o in it["options"]]}
            kept += 1
            if kept == n: break
    os.makedirs(out_dir, exist_ok=True)
    open(f"{out_dir}/questions.jsonl", "w").write("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs))
    json.dump(answers, open(f"{out_dir}/answers.json", "w"), ensure_ascii=False)
    print(len(qs), "questions", collections.Counter(a["family"] for a in answers.values()))
else:
    answers = json.load(open(f"{out_dir}/answers.json"))
    by = collections.defaultdict(list)
    for line in open(sys.argv[3]):
        r = json.loads(line); a = answers[r["id"]]
        right = {a["word"].lower(), *[x.lower() for x in a["aliases"]]}; wrong = {o.lower() for o in a["options"]} - right
        votes = collections.Counter()
        for readout in r["readouts"]:
            for t in readout["tokens"][:10]:
                k = t.strip().lower(); hit = None
                if k in right: hit = "RIGHT"
                elif k in wrong: hit = k
                elif len(k) >= 4:
                    starts = [o for o in right | wrong if o.startswith(k)]
                    if len(starts) == 1: hit = "RIGHT" if starts[0] in right else starts[0]
                if hit: votes[hit] += 1; break
        gold = votes.pop("RIGHT", 0)
        by[a["family"]].append((gold > max(votes.values(), default=0), r, a))
    total = [p for v in by.values() for p, _, _ in v]
    for fam, v in sorted(by.items()):
        print(f"{fam:28s} {sum(p for p, _, _ in v)}/{len(v)}")
        for p, r, a in v[:400]:
            if not p and "-v" in sys.argv: print("    FAIL", a["word"], a["options"], [ro["tokens"][:4] for ro in r["readouts"]])
    print(f"all {sum(total)}/{len(total)} = {sum(total) / len(total):.3f}")
