"""Sentences that end in a misspelled word that is NOT one token, with the word that was meant.

    python gen_typo2.py typo2_train.pt typo2_eval.pt [exclude_words.txt]

As gen_typo.py (encyclopedia sentences cut after a word that is then misspelled by one edit),
but for words of several tokens that start with a token of 4+ letters: the readout can name
such a word only by that opening piece. Words are split by a hash; words in exclude_words.txt
(the public bank's targets, which we validate on) are left out."""
import hashlib, random, re, sys, collections
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
import targets

rng = random.Random(12)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
exclude = {w.strip().lower() for w in open(sys.argv[3])} if len(sys.argv) > 3 else set()
wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:400000]")
lines = [t.strip().replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" , ", ", ").replace(" . ", ". ").replace(" 's", "'s") for t in wiki["text"] if len(t) > 200 and not t.strip().startswith("=")]
ok = {}


def usable(w):
    if w not in ok:
        ok[w] = w not in exclude and not targets.whole_tokens(tok, w) and bool(targets.prefix_tokens(tok, w))
    return ok[w]


def misspell(w):
    for _ in range(20):
        i = rng.randint(2, len(w) - 2)
        kind = rng.choice(["drop", "double", "swap", "replace"])
        if kind == "drop": m = w[:i] + w[i + 1 :]
        elif kind == "double": m = w[:i] + w[i] + w[i:]
        elif kind == "swap": m = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
        else: m = w[:i] + rng.choice("aeiou" if w[i] in "aeiou" else "bcdfghklmnprstvz") + w[i + 1 :]
        if m != w: return m
    return None


train, evals, per_word = [], [], collections.Counter()
rng.shuffle(lines)
for line in lines:
    words = line.split(" ")
    spots = [i for i in range(8, min(len(words), 45)) if re.fullmatch(r"[a-z]{7,16}", words[i]) and usable(words[i]) and per_word[words[i]] < 5]
    if not spots: continue
    i = rng.choice(spots); w = words[i]; m = misspell(w)
    if m is None: continue
    start = max(0, i - rng.randint(8, 30))
    text = " ".join(words[start:i] + [m]); text = text[0].upper() + text[1:]
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > 64: continue
    per_word[w] += 1
    held = int(hashlib.md5(w.encode()).hexdigest(), 16) % 12 == 0
    (evals if held else train).append({"ids": ids, "label": 0, "word": w, "typo": m, "text": text})
    if len(train) >= 40000: break
words = sorted({e["word"] for e in evals})
evals = evals[:1000]
for e in evals:
    e["options"] = rng.sample([w for w in words if w != e["word"] and w[:4] != e["word"][:4]], 4) + [e["word"]]
torch.save(train, sys.argv[1]); torch.save(evals, sys.argv[2])
print(len(train), "train,", len(evals), "eval,", len({t["word"] for t in train}), "train words,", len(words), "held-out words")
for e in evals[:6]: print(repr(e["text"][-90:]), "->", e["word"], [tok.decode([t]) for t in targets.prefix_tokens(tok, e["word"])])
