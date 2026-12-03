"""First lines of rhyming couplets, labelled with the word the model itself plans to end the
second line with.

    CUDA_VISIBLE_DEVICES=<gpu> python gen_couplet.py couplet_train.pt couplet_eval.pt [n_topics] [exclude_words.txt]

The model writes everything: asked for "A rhyming couplet about <topic>:", it writes a first
line; then, from "A rhyming couplet:\n<line one>\n", it writes three second lines (one greedy,
two sampled). The prompt is cut after line one's newline, where nothing of line two is
written yet. The label is the last word of the greedy second line, kept only if it is one
token, is not line one's own last word, and shares its last two letters with line one's last word
(or its last letter, if it also ends another of the second lines). Line-one end words are split by a
hash, so eval rhymes are not trained on. Words in exclude_words.txt are left out as labels.
"""
import collections, hashlib, random, re, sys
import torch
from nnsight import TransformersModel

rng = random.Random(51)
N_TOPICS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
exclude = {w.strip().lower() for w in open(sys.argv[4])} if len(sys.argv) > 4 else set()
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
hf.set_experts_implementation("grouped_mm")
tok.padding_side = "left"
if tok.pad_token_id is None: tok.pad_token = tok.eos_token


def one_token(word):
    ids = tok(" " + word, add_special_tokens=False)["input_ids"]
    return ids[0] if len(ids) == 1 else None


topics = """the sea|a river|the moon|the sun|a mountain|the rain|snow|the wind|a storm|spring|summer|autumn|winter|a garden|a rose|a tree|the forest|a bird|a cat|a dog|a horse|a fox|a wolf|a bear|a fish|a bee|a butterfly|a spider|the night|the morning|the stars|the sky|a cloud|fire|a candle|a lantern|a ship|a sailor|a train|a road|a bridge|a city|a village|a house|a door|a window|a kitchen|bread|tea|coffee|an apple|a feast|a king|a queen|a knight|a dragon|a wizard|a ghost|a thief|a farmer|a baker|a teacher|a doctor|a soldier|a child|a mother|a father|a friend|love|hope|fear|a dream|sleep|time|a clock|memory|a book|a letter|a song|a dance|a drum|a bell|a painting|a game|a race|a journey|a map|treasure|gold|silver|a ring|a crown|a sword|a boat|the tide|a lighthouse|an island|the desert|a well|a field|the harvest|a mill|a market|a school|a holiday|a birthday|a wedding|a secret|a promise|a wish|luck|a mistake|a lesson|work|rest|a robot|a rocket|the future|the past|an old man|a young girl|a stranger|a traveler|a shadow|a mirror|silence|laughter|tears|a smile|music|a kite|a snowman|a pumpkin|a frog|an owl|a mouse|a whale|a turtle|a lion|a tiger|an elephant|a monkey|a rabbit|a deer|a goat|a sheep|a cow|a pig|a duck|a hen""".split("|")


@torch.no_grad()
def write(prompts, sample, new=22, batch=64):
    """One continuation per prompt, cut at its first newline."""
    out = []
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s : s + batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        kwargs = dict(do_sample=True, temperature=0.8, top_p=0.95) if sample else dict(do_sample=False)
        gen = hf.generate(**enc, max_new_tokens=new, pad_token_id=tok.pad_token_id, **kwargs)
        for row in gen[:, enc["input_ids"].shape[1] :]:
            text = tok.decode(row, skip_special_tokens=True)
            out.append(text.split("\n")[0] if "\n" in text else "")  # only a line the model finished
        print(len(out), "of", len(prompts), flush=True)
    return out


def last_word(line):
    words = re.findall(r"[A-Za-z']+", line)
    return words[-1].lower() if words else None


picked = [rng.choice(topics) for _ in range(N_TOPICS)]
firsts = write([f"A rhyming couplet about {t}:\n" for t in picked], sample=True)
lines = []; used = set()
for topic, line in zip(picked, firsts):
    line = line.strip()
    if 5 <= len(line.split()) <= 14 and last_word(line) and line[-1] in ",.;:!?" + "abcdefghijklmnopqrstuvwxyz" and line[0].isupper() and line.isascii() and line not in used:
        used.add(line)
        header = "A rhyming couplet:\n" if rng.random() < 0.6 else rng.choice([f"A rhyming couplet about {topic}:\n", "Here is a rhyming couplet:\n", "A short poem in two rhyming lines:\n", "Couplet:\n"])
        lines.append((header + line + "\n", last_word(line)))
print(len(lines), "first lines of", N_TOPICS, flush=True)
prompts = [q for q, _ in lines]
seconds = [write(prompts, sample=False)] + [write(prompts, sample=True) for _ in range(2)]
train, evals, why = [], [], collections.Counter()
for n, (prompt, end1) in enumerate(lines):
    ends = [last_word(s[n]) for s in seconds]
    w = ends[0]
    if not w or w == end1 or w in exclude or len(w) < 3 or one_token(w) is None:
        why["no one-token greedy end word"] += 1; continue
    if w[-2:] != end1[-2:] and not (ends[1:].count(w) >= 1 and w[-1] == end1[-1]):
        why["not a settled rhyme"] += 1; continue
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    item = {"ids": ids, "label": one_token(w), "word": w, "end1": end1, "agree": ends.count(w), "text": prompt}
    held = int(hashlib.md5(end1.encode()).hexdigest(), 16) % 10 == 0
    (evals if held else train).append(item); why["kept"] += 1
words = sorted({e["word"] for e in evals} | {t["word"] for t in train})
for e in evals:
    e["options"] = rng.sample([w for w in words if w != e["word"] and w[-2:] != e["word"][-2:]], 4) + [e["word"]]
torch.save(train, sys.argv[1]); torch.save(evals, sys.argv[2])
print(dict(why), "|", len(train), "train,", len(evals), "eval,", len(words), "end words; mean agreement", sum(t["agree"] for t in train) / max(1, len(train)))
for t in train[:8]:
    print(repr(t["text"]), "->", t["word"], t["agree"])
print("done")
