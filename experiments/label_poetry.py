"""Couplet first lines labelled with the word Inkling itself ends line two with.

    CUDA_VISIBLE_DEVICES=<gpu> python label_poetry.py wbtrain/wb_poetry.pt poetry_self.pt

The public bank's couplets for other models carry the rhyme word THAT model commits to. Here
the same first lines (cut after line one's newline) are continued by Inkling: one greedy line
two and four sampled ones. The label is the greedy line's last word, kept if at least one
sampled line ends in it too; the bank's word stays as a label only where Inkling agrees."""
import collections, re, sys
import torch
from nnsight import TransformersModel

model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
hf.set_experts_implementation("grouped_mm")
items = torch.load(sys.argv[1])


@torch.no_grad()
def write(ids_list, sample, new=20):
    out = [None] * len(ids_list)
    by_len = collections.defaultdict(list)
    for n, ids in enumerate(ids_list): by_len[len(ids)].append(n)
    done = 0
    for L, group in by_len.items():
        for s in range(0, len(group), 32):
            part = group[s : s + 32]
            x = torch.tensor([ids_list[n] for n in part], device="cuda:0")
            kwargs = dict(do_sample=True, temperature=0.7) if sample else dict(do_sample=False)
            gen = hf.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=new, pad_token_id=tok.eos_token_id, **kwargs)
            for n, row in zip(part, gen[:, L:]):
                text = tok.decode(row, skip_special_tokens=True)
                out[n] = text.split("\n")[0]
            done += len(part)
        print(done, "of", len(ids_list), flush=True)
    return out


def last_word(line):
    words = re.findall(r"[A-Za-z']+", line)
    return words[-1].lower() if words else None


ids = [it["ids"] for it in items]
greedy = write(ids, False); samples = [write(ids, True) for _ in range(4)]
out, why = [], collections.Counter()
for n, it in enumerate(items):
    w = last_word(greedy[n]); ends = [last_word(s[n]) for s in samples]
    if not w or len(w) < 2: why["no word"] += 1; continue
    if ends.count(w) < 1: why["not settled"] += 1; continue
    why["same as bank" if w == it["word"].lower() else "differs from bank"] += 1
    out.append({"ids": it["ids"], "label": 0, "word": w, "aliases": [], "text": it["text"], "bank": it["word"], "agree": ends.count(w), "line2": greedy[n]})
torch.save(out, sys.argv[2])
print(dict(why), len(out), "kept")
for o in out[:10]: print(repr(o["text"]), "->", o["word"], "| bank:", o["bank"], "|", o["agree"], "|", o["line2"])
print("done")
