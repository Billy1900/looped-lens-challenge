"""Couplet first lines labelled with the word Inkling itself ends line two with.

    CUDA_VISIBLE_DEVICES=<gpu> python gen_couplet2.py wbtrain/wb_poetry.pt couplet2_train.pt couplet2_eval.pt [n_new]

First lines come from two places: the public bank's couplets for OTHER models (their own rhyme
labels are dropped: two thirds of them are not the word Inkling writes), and first lines that
Inkling writes itself when asked for a couplet about a topic. Each prompt is cut after line
one's newline. Inkling then writes line two, once greedily and twice sampled; the label is the
greedy line's last word, and `agree` says how many sampled lines end the same way. Prompts are
batched by length, with no padding. First lines whose last word hashes to 0 mod 10 go to eval."""
import collections, hashlib, random, re, sys
import torch
from nnsight import TransformersModel

rng = random.Random(52)
N_NEW = int(sys.argv[4]) if len(sys.argv) > 4 else 5000
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
hf.set_experts_implementation("grouped_mm")
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
topics = """the sea|a river|the moon|the sun|a mountain|the rain|snow|the wind|a storm|spring|summer|autumn|winter|a garden|a rose|a tree|the forest|a bird|a cat|a dog|a horse|a fox|a wolf|a bear|a fish|a bee|a butterfly|a spider|the night|the morning|the stars|the sky|a cloud|fire|a candle|a lantern|a ship|a sailor|a train|a road|a bridge|a city|a village|a house|a door|a window|a kitchen|bread|tea|coffee|an apple|a feast|a king|a queen|a knight|a dragon|a wizard|a ghost|a thief|a farmer|a baker|a teacher|a doctor|a soldier|a child|a mother|a father|a friend|love|hope|fear|a dream|sleep|time|a clock|memory|a book|a letter|a song|a dance|a drum|a bell|a painting|a game|a race|a journey|a map|treasure|gold|silver|a ring|a crown|a sword|a boat|the tide|a lighthouse|an island|the desert|a well|a field|the harvest|a mill|a market|a school|a holiday|a birthday|a wedding|a secret|a promise|a wish|luck|a mistake|a lesson|work|rest|a robot|a rocket|the future|the past|an old man|a young girl|a stranger|a traveler|a shadow|a mirror|silence|laughter|tears|a smile|music|a kite|a snowman|a pumpkin|a frog|an owl|a mouse|a whale|a turtle|a lion|a tiger|an elephant|a monkey|a rabbit|a deer|a goat|a sheep|a cow|a pig|a duck|a hen""".split("|")


@torch.no_grad()
def write(ids_list, sample, new=20):
    out = [None] * len(ids_list); by_len = collections.defaultdict(list); done = 0
    for n, ids in enumerate(ids_list): by_len[len(ids)].append(n)
    for L, group in by_len.items():
        for s in range(0, len(group), 96):
            part = group[s : s + 96]
            x = torch.tensor([ids_list[n] for n in part], device="cuda:0")
            kwargs = dict(do_sample=True, temperature=0.8, top_p=0.95) if sample else dict(do_sample=False)
            gen = hf.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=new, pad_token_id=tok.eos_token_id, **kwargs)
            for n, row in zip(part, gen[:, L:]):
                text = tok.decode(row, skip_special_tokens=True)
                out[n] = text.split("\n")[0] if "\n" in text else ""  # only a line the model finished
            done += len(part)
    print("wrote", done, flush=True)
    return out


def last_word(line):
    words = re.findall(r"[A-Za-z']+", line)
    return words[-1].lower() if words else None


prompts = [it["text"] for it in torch.load(sys.argv[1])]
picked = [rng.choice(topics) for _ in range(N_NEW)]
firsts = write([enc(f"A rhyming couplet about {t}:\n") for t in picked], sample=True)
used = set(prompts)
for topic, line in zip(picked, firsts):
    line = line.strip()
    if 5 <= len(line.split()) <= 14 and last_word(line) and line[0].isupper() and line.isascii():
        p = "A rhyming couplet:\n" + line + "\n"
        if p not in used: used.add(p); prompts.append(p)
print(len(prompts), "first lines", flush=True)
ids = [enc(p) for p in prompts]
greedy = write(ids, False); samples = [write(ids, True) for _ in range(2)]
train, evals, why = [], [], collections.Counter()
for n, p in enumerate(prompts):
    end1 = last_word(p.split("\n")[1]); w = last_word(greedy[n])
    if not w or len(w) < 2 or w == end1: why["no new end word"] += 1; continue
    agree = sum(last_word(s[n]) == w for s in samples)
    item = {"ids": ids[n], "label": 0, "word": w, "aliases": [], "text": p, "end1": end1, "agree": agree, "line2": greedy[n]}
    (evals if int(hashlib.md5(end1.encode()).hexdigest(), 16) % 10 == 0 else train).append(item); why[f"agree {agree}"] += 1
words = sorted({i["word"] for i in train + evals})
for e in evals:
    rhymes = [w for w in words if w != e["word"] and w[-2:] == e["word"][-2:]]
    e["options"] = (rng.sample(rhymes, min(4, len(rhymes))) + rng.sample([w for w in words if w != e["word"]], 4))[:4] + [e["word"]]
torch.save(train, sys.argv[2]); torch.save(evals, sys.argv[3])
print(dict(why), len(train), "train", len(evals), "eval")
for t in train[-8:]: print(repr(t["text"]), "->", t["word"], t["agree"], "|", t["line2"])
print("done")
