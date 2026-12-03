"""Sentences that end in a misspelled word, with the word that was meant as the label.

    python gen_typo.py typo_train.pt typo_eval.pt

Made from encyclopedia text: a sentence is cut right after a word that is one token of the
model's vocabulary, and that word is misspelled by one edit (a letter dropped, doubled, swapped
with its neighbour or replaced). The label comes from this construction and from nothing else.
Words are split in two by a hash, so the eval file's words never appear as training targets.
"""
import hashlib, random, re, sys, collections
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

rng = random.Random(11)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:400000]")
lines = [t.strip().replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" , ", ", ").replace(" . ", ". ").replace(" 's", "'s") for t in wiki["text"] if len(t) > 200 and not t.strip().startswith("=")]
single = {}


def one_token(word):
    if word not in single:
        ids = tok(" " + word, add_special_tokens=False)["input_ids"]
        single[word] = ids[0] if len(ids) == 1 else None
    return single[word]


def misspell(w):
    for _ in range(20):
        i = rng.randint(1, len(w) - 2)
        kind = rng.choice(["drop", "double", "swap", "replace"])
        if kind == "drop":
            m = w[:i] + w[i + 1 :]
        elif kind == "double":
            m = w[:i] + w[i] + w[i:]
        elif kind == "swap":
            m = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
        else:
            m = w[:i] + rng.choice("aeiou" if w[i] in "aeiou" else "bcdfghklmnprstvz") + w[i + 1 :]
        if m != w and one_token(m) is None and len(tok(" " + m, add_special_tokens=False)["input_ids"]) >= 2:
            return m
    return None


train, evals, per_word = [], [], collections.Counter()
rng.shuffle(lines)
for line in lines:
    words = line.split(" ")
    spots = [i for i in range(8, min(len(words), 45)) if re.fullmatch(r"[a-z]{6,14}", words[i]) and one_token(words[i]) is not None and per_word[words[i]] < 12]
    if not spots:
        continue
    i = rng.choice(spots)
    w = words[i]
    m = misspell(w)
    if m is None:
        continue
    start = max(0, i - rng.randint(8, 30))
    text = " ".join(words[start:i] + [m])
    text = text[0].upper() + text[1:]
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > 64:
        continue
    per_word[w] += 1
    held = int(hashlib.md5(w.encode()).hexdigest(), 16) % 10 == 0
    (evals if held else train).append({"ids": ids, "label": one_token(w), "word": w, "typo": m, "text": text})
    if len(train) >= 70000:
        break
words = sorted({e["word"] for e in evals})
evals = evals[:1500]
for e in evals:
    e["options"] = rng.sample([w for w in words if w != e["word"]], 4) + [e["word"]]
torch.save(train, sys.argv[1]); torch.save(evals, sys.argv[2])
print(len(train), "train,", len(evals), "eval,", len({t["word"] for t in train}), "train words,", len(words), "held-out words")
for e in evals[:6]:
    print(repr(e["text"][-90:]), "->", e["word"])
