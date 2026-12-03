"""More training prompts, none of them a question: instructions and sentences to complete, for
the same kinds as make_prompts2/3 (facts, sums, sequences). python make_prompts4.py practice.jsonl prompts4.pt
The eval families `capital`, `language`, `opposite` and all two-step questions stay left out."""
import json, random, sys, collections
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

rng = random.Random(4)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
SUFFIX = [" Answer in one word."] * 7 + [" Answer with a single word.", " Give a one-word answer.", ""]
TELL = {
    "P17": ["Name the country where {} is located.", "Tell me the country that {} is in."],
    "P641": ["Name the sport that {} plays.", "Name the sport that the athlete {} plays professionally."],
    "P1303": ["Name the instrument that {} plays.", "Name the instrument that the musician {} is famous for playing."],
    "P30": ["Name the continent where {} is located."],
    "P27": ["Name the country that {} is a citizen of."],
    "P19": ["Name the city where {} was born."],
    "P20": ["Name the city where {} died."],
    "P106": ["State the occupation of {}."],
    "P103": ["State the native language of {}."],
    "P176": ["Name the company that makes {}."],
    "P495": ["Name the country where {} was created."],
    "P159": ["Name the city where {} has its headquarters."],
    "P413": ["State the position that {} plays."],
    "P136": ["Name the genre of music that {} plays."],
    "P364": ["State the original language of {}."],
}
SKIP = {"P36", "P37", "P190", "P264"}
qs = []
cf = load_dataset("azhx/counterfact", split="train")
for r in cf["requested_rewrite"]:
    rel, subject = r["relation_id"], r["subject"]
    if rel in SKIP:
        continue
    sentence = r["prompt"].format(subject)
    qs.append(("fill", sentence, False))
    qs.append(("fill2", rng.choice(["Finish this sentence: ", "Fill in the blank: "]) + sentence + rng.choice(["", " ___."]), True))
    for template in TELL.get(rel, []):
        qs.append(("tell", template.format(subject), True))
WORD = {"+": ["plus", "+"], "-": ["minus", "-"], "*": ["times", "*", "multiplied by"], "/": ["divided by", "/"]}
for _ in range(14000):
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
    form = rng.choice(["{a} {w} {b} =", "{a} {w} {b} equals", "The result of {a} {w} {b} is", "Calculate {a} {w} {b}.", "Compute {a} {w} {b}.", "Work out {a} {w} {b}.", "Tell me what {a} {w} {b} is."])
    qs.append(("arith", form.format(a=a, w=w, b=b), form.endswith(".")))
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
cal = []
for name, cycle in (("day", DAYS), ("month", MONTHS)):
    for x in cycle:
        for rel in ("after", "before"):
            cal += [(f"The {name} {rel} {x} is", False), (f"The {name} that comes {rel} {x} is", False), (f"Name the {name} {rel} {x}.", True), (f"Tell me the {name} that comes {rel} {x}.", True), (f"State which {name} comes {rel} {x}.", True)]
for n in range(0, 60):
    cal += [(f"The number after {n} is", False), (f"Name the number that comes before {n + 1}.", True)]
for i, x in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXY"):
    cal += [(f"The letter after {x} is", False), (f"Name the letter that comes after {x}.", True)]
qs += [("sequence", q, s) for q, s in cal * 5]
rng.shuffle(qs)
buckets, count = collections.defaultdict(list), collections.Counter()
for source, q, suffix in qs:
    ids = tok(HEAD + q + (rng.choice(SUFFIX) if suffix else "") + TAIL + "<|content_text|>", add_special_tokens=False)["input_ids"]
    if len(ids) > 100:
        continue
    buckets[len(ids)].append(ids)
    count[source] += 1
torch.save(dict(buckets), sys.argv[2])
print(dict(count), sum(count.values()))
