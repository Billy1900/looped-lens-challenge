"""More public WorkspaceBench families as held-out checks, in the item format of the eval files:
word-in-mind chat turns (read where the model's turn opens, and inside its reply) and chains of
steps asked in chat (the value after the first step).  python prep_bank2.py practice.jsonl
Writes diag_mind_open.pt, diag_mind_reply.pt, diag_chain.pt and bank_words.txt (their targets,
to leave out of our own training prompts)."""
import json, random, sys, torch
from transformers import AutoTokenizer
rng = random.Random(7)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
B = "ext/wb/adapted/inkling-2-mini/"
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
dm = json.load(open(B + "directed_modulation.json"))["items"]
concepts = sorted({i["concept"] for i in dm})
opened, reply = [], []
for i in dm:
    options = rng.sample([c for c in concepts if c != i["concept"]], 4) + [i["concept"]]
    base = {"word": i["concept"], "aliases": [], "options": options, "label": 0}
    ids = enc(HEAD + i["prompt"] + TAIL)
    opened.append({**base, "ids": ids, "text": tok.decode(ids)})
    r = enc("<|content_text|>" + i["assistant"])
    ids2 = ids + r[: 1 + len(r) // 2]
    reply.append({**base, "ids": ids2, "text": tok.decode(ids2)})
chain = []
for i in json.load(open(B + "chain_intermediates.json"))["items"]:
    gold = str(i["intermediates"][0])
    options = [str(o) for o in i["mc"][0]["options"] if str(o) != gold][:4] + [gold]
    ids = enc(HEAD + i["prompt"] + TAIL)
    chain.append({"ids": ids, "word": gold, "aliases": [], "options": options, "label": 0, "text": tok.decode(ids)})
torch.save(opened, "diag_mind_open.pt"); torch.save(reply, "diag_mind_reply.pt"); torch.save(chain, "diag_chain.pt")
words = set(concepts)
for f in ("diag_items.json", "diag_items2.json", "diag_items3.json", "diag_items4.json"):
    words |= {i["word"] for i in json.load(open(f))}
open("bank_words.txt", "w").write("\n".join(sorted(w.lower() for w in words)) + "\n")
print(len(opened), len(reply), len(chain), "items;", len(words), "target words")
print(repr(reply[0]["text"][-200:]), reply[0]["word"], reply[0]["options"]); print(repr(chain[0]["text"][-230:]), chain[0]["word"], chain[0]["options"])
