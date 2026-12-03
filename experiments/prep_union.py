"""Put the plain-completion data in the labelled format, so one lens can be fitted on all kinds.
python prep_union.py  ->  rawlab/train.pt (label = the model's own most likely next token) and
compl_eval.pt / rawlab/eval.pt (plain-text, no-question-mark eval questions from eval.jsonl)."""
import json, os, torch
os.makedirs("rawlab", exist_ok=True)
d = torch.load("rawdata/train.pt")
g = torch.Generator().manual_seed(0)
pick = torch.randperm(d["acts"].shape[0], generator=g)[:40000]
torch.save({"acts": d["acts"][pick, 0].clone(), "label": d["ids"][pick, 0].long(), "visits": d["visits"]}, "rawlab/train.pt")
del d
e = torch.load("rawdata/eval.pt")
qs = [json.loads(l) for l in open("eval.jsonl")]
keep = [n for n, q in enumerate(qs) if q["wrapper"] == "raw" and "?" not in q["prompt"]]
items = [{"word": qs[n]["intermediate"], "options": qs[n]["options"], "aliases": qs[n]["aliases"], "kind": qs[n]["kind"] + "/" + qs[n]["family"], "text": qs[n]["prompt"]} for n in keep]
for tag, sel in (("answer", [i for i, it in enumerate(items) if it["kind"].startswith("answer")]), ("hidden", [i for i, it in enumerate(items) if it["kind"].startswith("hidden")])):
    torch.save([items[i] for i in sel], f"compl_{tag}_eval.pt")
    torch.save({"acts": e["acts"][[keep[i] for i in sel], 0].clone(), "visits": e["visits"]}, f"rawlab/eval_{tag}.pt")
    print(tag, len(sel))
