"""Plain-text prompts that stop where a word is due, to fit a lens for plain-text questions.

    python make_raw.py raw_prompts.pt

Sentences to complete from the public CounterFact dataset (its own phrasings, for its subjects
and their neighbours; its answers are not used), sums, sequences, and encyclopedia text cut at
a random word. The lens is trained at the last token toward the model's own next-token
distribution at that same token. The eval families `capital`, `language`, `opposite` and every
two-step question are left out.
"""
import random, sys, collections
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

rng = random.Random(7)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
MINE = {
    "P17": ["{} is located in the country of", "The country where {} is located is"],
    "P641": ["The sport played by {} is", "{} is a professional player of the sport of"],
    "P1303": ["The instrument played by {} is the", "{} is famous for playing the"],
    "P30": ["The continent where {} is located is"],
    "P27": ["{} is a citizen of the country of"],
    "P19": ["The city where {} was born is"],
    "P106": ["The occupation of {} is"],
    "P103": ["The native language of {} is"],
    "P176": ["The company that makes {} is"],
    "P495": ["The country where {} was created is"],
    "P159": ["The headquarters of {} are in the city of"],
}
SKIP = {"P36", "P37", "P190", "P264"}
texts = []
cf = load_dataset("azhx/counterfact", split="train")
for row in cf:
    r = row["requested_rewrite"]
    if r["relation_id"] in SKIP:
        continue
    texts.append(("fact", r["prompt"].format(r["subject"])))
    for template in MINE.get(r["relation_id"], []):
        texts.append(("fact_mine", template.format(r["subject"])))
    for s in rng.sample(row["neighborhood_prompts"], 3):
        texts.append(("neighbour", s))
WORD = {"+": ["plus", "+"], "-": ["minus", "-"], "*": ["times", "*", "multiplied by"], "/": ["divided by", "/"]}
for _ in range(20000):
    op = rng.choice("++---**/")
    if op == "*":
        a, b = rng.randint(0, 12), rng.randint(0, 12)
    elif op == "/":
        b = rng.randint(1, 12); a = b * rng.randint(0, 12)
    else:
        a, b = rng.randint(0, 99), rng.randint(0, 40)
        if op == "-" and a < b:
            a, b = b, a
    w = rng.choice(WORD[op])
    texts.append(("arith", rng.choice(["{a} {w} {b} =", "{a} {w} {b} =", "{a} {w} {b} equals", "The result of {a} {w} {b} is", "{a} {w} {b} is equal to", "Q: {a} {w} {b}\nA:"]).format(a=a, w=w, b=b)))
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
seq = []
for name, cycle in (("day", DAYS), ("month", MONTHS)):
    for x in cycle:
        for rel in ("after", "before"):
            seq += [f"The {name} {rel} {x} is", f"The {name} that comes {rel} {x} is", f"The {name} right {rel} {x} is", f"{x} comes right {'before' if rel == 'after' else 'after'} the {name} of" if name == "month" else f"{x} comes right {'before' if rel == 'after' else 'after'}"]
for n in range(0, 60):
    seq += [f"The number after {n} is", f"The number before {n + 1} is"]
for x in "ABCDEFGHIJKLMNOPQRSTUVWXY":
    seq += [f"The letter after {x} is"]
texts += [("sequence", s) for s in seq * 6]
wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:80000]")
paragraphs = [t.strip() for t in wiki["text"] if len(t) > 300]
for t in rng.sample(paragraphs, 20000):
    words = t.split(" ")
    texts.append(("wiki", " ".join(words[: rng.randint(6, min(40, len(words) - 1))])))
rng.shuffle(texts)
buckets, count = collections.defaultdict(list), collections.Counter()
for source, text in texts:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not 3 <= len(ids) <= 64:
        continue
    buckets[len(ids)].append(ids)
    count[source] += 1
torch.save(dict(buckets), sys.argv[1])
print(dict(count), sum(count.values()))
