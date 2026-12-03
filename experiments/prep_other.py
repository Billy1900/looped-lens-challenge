"""Training families from the public WorkspaceBench adaptations for OTHER models.

    python prep_other.py practice.jsonl out_dir

The bank's adaptation for Inkling 2 Mini is what we validate on, so it is not used here: an
item is dropped if its prompt is in that adaptation, or if its target word is one of that
adaptation's targets in the same family. Plain families are fed as they are; chat families in
the challenge's chat render; a couplet is cut after line one's newline. The label is the
item's intermediate (aliases: its other listed forms)."""
import collections, json, os, sys
import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
out_dir = sys.argv[2]; os.makedirs(out_dir, exist_ok=True)
BASE = "ext/wb/adapted/"
FAMILIES = ["multihop_st", "multilingual_st", "typo", "poetry", "basic_readout_st", "multihop", "multilingual", "wrong_intermediate", "basic_readout", "multilingual_typo", "directed_modulation", "arithmetic_intermediates"]


def items(path):
    if not os.path.exists(path): return []
    d = json.load(open(path))
    if isinstance(d, list): return d
    for k in ("items", "data"):
        if isinstance(d.get(k), list): return d[k]
    for v in d.values():
        if isinstance(v, list) and v and isinstance(v[0], dict): return v
    return []


def gold(it):
    if "concept" in it: return it["concept"], []
    inter = [str(x) for x in it.get("intermediates", [])]
    if not inter: return None, []
    alts = inter[1:]
    for u in it.get("units", [])[:1]:
        alts += [m for m in u.get("match", []) if m != inter[0]]
    mc = it.get("mc", {})
    if isinstance(mc, dict): alts += mc.get("aliases", []) if isinstance(mc.get("aliases"), list) else []
    return inter[0], sorted(set(alts))


def render(fam, it):
    p = it["prompt"]
    if fam == "poetry":
        head, line1 = p.split("\n")[:2]
        return head + "\n" + line1 + "\n"
    chat = it.get("eval_render", "").startswith("chat") or fam in ("directed_modulation", "arithmetic_intermediates", "basic_readout_st", "basic_readout")
    return HEAD + p + TAIL if chat else p


for fam in FAMILIES:
    own = items(BASE + f"inkling-2-mini/{fam}.json")
    own_prompts = {i["prompt"] for i in own}; own_words = {(gold(i)[0] or "").lower() for i in own}
    seen, out, why = set(), [], collections.Counter()
    for m in sorted(os.listdir(BASE)):
        if m in ("inkling-2-mini", "README.md"): continue
        for it in items(BASE + f"{m}/{fam}.json"):
            if "prompt" not in it: continue
            word, aliases = gold(it)
            text = render(fam, it)
            if text in seen: continue
            seen.add(text)
            if word is None: why["no target"] += 1; continue
            if it["prompt"] in own_prompts: why["in Inkling's bank"] += 1; continue
            if word.lower() in own_words and fam != "arithmetic_intermediates": why["target is one of Inkling's bank"] += 1; continue
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) > 110: why["too long"] += 1; continue
            out.append({"ids": ids, "label": 0, "word": word, "aliases": aliases, "text": text})
            why["kept"] += 1
    torch.save(out, f"{out_dir}/wb_{fam}.pt")
    print(f"{fam:26s}", dict(why), "|", repr(out[0]["text"][-70:]) if out else "", "->", out[0]["word"] if out else "")
