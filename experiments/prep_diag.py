"""diag_items.json (public WorkspaceBench single-token banks) -> one items file per family.
Used only to find out which kind of question each scored dataset holds and to check a lens that
is already built; nothing is trained on these."""
import json, collections, torch
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
fams = collections.defaultdict(list)
for it in json.load(open("diag_items.json")):
    ids = tok(it["text"], add_special_tokens=False)["input_ids"]
    fams[it["family"]].append({"ids": ids, "label": 0, "word": it["word"], "aliases": it["aliases"], "options": it["options"], "text": it["text"]})
for fam, items in fams.items():
    torch.save(items, f"diag_{fam}.pt")
    print(fam, len(items), "last tokens:", collections.Counter(repr(tok.decode([i["ids"][-1]])) for i in items).most_common(4))
