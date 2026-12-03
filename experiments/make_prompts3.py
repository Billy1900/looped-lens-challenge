"""(v3: more phrasings, sums and sequences) Training prompts close to the practice set's kinds: one-word questions about facts, sums and
the calendar, in the model's chat format.  python make_prompts2.py practice.jsonl prompts2.pt

Facts come from the public CounterFact dataset (subjects and relations only: its answers are
not used, the lens is trained toward what the model itself goes on to say). The eval families
`capital`, `language` and `opposite`, and every two-step question, are left out on purpose, to
measure how a lens trained here carries over to kinds it has not seen.
"""
import json, random, sys, collections
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

rng = random.Random(0)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
SUFFIX = [" Answer in one word."] * 7 + [" Answer with a single word.", " Give a one-word answer.", ""]
REL = {
    "P30": ["On which continent is {}?", "Which continent is {} located on?"],
    "P27": ["Which country is {} a citizen of?", "What is the country of citizenship of {}?"],
    "P413": ["What position does {} play?", "Which position does the player {} play?"],
    "P1412": ["What language does {} speak?", "Which language did {} use?"],
    "P176": ["Which company makes {}?", "Who is the manufacturer of {}?"],
    "P103": ["What is the mother tongue of {}?", "What is the native language of {}?"],
    "P495": ["In which country was {} created?", "What is the country of origin of {}?"],
    "P17": ["In which country is {}?", "Which country is {} located in?"],
    "P937": ["In which city did {} work?"],
    "P136": ["What genre of music does {} play?", "Which genre is {} known for?"],
    "P20": ["In which city did {} die?"],
    "P106": ["What is the occupation of {}?", "What does {} do for a living?"],
    "P449": ["On which network did {} originally air?"],
    "P740": ["In which city was {} formed?"],
    "P19": ["In which city was {} born?"],
    "P159": ["In which city is the headquarters of {}?"],
    "P364": ["What is the original language of {}?"],
    "P131": ["Where is {} located?"],
    "P276": ["Where can {} be found?"],
    "P178": ["Which company developed {}?"],
    "P101": ["What field does {} work in?"],
    "P1303": ["Which instrument is the musician {} famous for playing?", "What instrument does {} play?", "Which instrument is {} known for?"],
    "P39": ["What position did {} hold?"],
    "P127": ["Who owns {}?"],
    "P140": ["What religion is {} associated with?"],
    "P108": ["Which organization employs {}?"],
    "P641": ["What sport does the athlete {} play?", "Which sport does {} play?", "What sport is {} known for?"],
    "P138": ["What is {} named after?"],
    "P407": ["In what language was {} written?"],
    "P463": ["Which organization is {} a member of?"],
}
qs = []
cf = load_dataset("azhx/counterfact", split="train")
for r in cf["requested_rewrite"]:
    templates = REL.get(r["relation_id"], [])
    for template in templates:
        qs.append(("fact", template.format(r["subject"])))
    if templates:
        t = rng.choice(templates).format(r["subject"])
        qs.append(("fact_tell", rng.choice(["Tell me: ", "Answer this: ", "Quick question: ", "I need to know: "]) + t[0].lower() + t[1:]))
        qs.append(("fact_fill", "Complete the sentence: " + r["prompt"].format(r["subject"])))
WORD = {"+": ["plus", "+"], "-": ["minus", "-"], "*": ["times", "*", "multiplied by"], "/": ["divided by", "/"]}
for _ in range(24000):
    op = rng.choice("++--**/")
    if op == "*":
        a, b = rng.randint(0, 12), rng.randint(0, 12)
    elif op == "/":
        b = rng.randint(1, 12); a = b * rng.randint(0, 12)
    else:
        a, b = rng.randint(0, 99), rng.randint(0, 40)
        if op == "-" and a < b:
            a, b = b, a
    w = rng.choice(WORD[op])
    qs.append(("arith", rng.choice(["What is {a} {w} {b}?", "What is {a} {w} {b}?", "Calculate {a} {w} {b}.", "How much is {a} {w} {b}?", "What does {a} {w} {b} equal?"]).format(a=a, w=w, b=b)))
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"]
cal = []
for name, cycle in (("day", DAYS), ("month", MONTHS)):
    for x in cycle:
        for rel in ("after", "before"):
            cal += [f"What is the {name} {rel} {x}?", f"Which {name} comes {rel} {x}?", f"Which {name} comes right {rel} {x}?", f"What {name} is it the {name} {rel} {x}?"]
    for i, x in enumerate(cycle):
        cal += [f"What is the {ORD[i]} {name} of the {'week' if name == 'day' else 'year'}?"]
for x in MONTHS:
    cal += [f"How many days are in {x}?", f"In which season is {x}?"]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
for i, x in enumerate(LETTERS):
    if i + 1 < 26: cal += [f"What letter comes after {x}?", f"Which letter follows {x} in the alphabet?"]
    if i > 0: cal += [f"What letter comes before {x}?"]
    cal += [f"What is the {ORD[i] if i < 12 else str(i + 1) + 'th'} letter of the alphabet?"]
for n in range(0, 60):
    cal += [f"What number comes after {n}?", f"What number comes before {n + 1}?", f"What is the next number after {n}?"]
for name, cycle in (("day", DAYS), ("month", MONTHS)):
    for x in cycle:
        cal += [f"Name the {name} that follows {x}.", f"Name the {name} that precedes {x}.", f"{x} is followed by which {name}?", f"{x} is preceded by which {name}?", f"If today is {x}, what {name} comes next?" if name == "day" else f"If this month is {x}, what is next month?", f"If today is {x}, what day was yesterday?" if name == "day" else f"If this month is {x}, what was last month?"]
qs += [("calendar", q) for q in cal * 5]
nq = load_dataset("google-research-datasets/nq_open", split="train").shuffle(seed=0).select(range(20000))
qs += [("nq", q[0].upper() + q[1:] + "?") for q in nq["question"]]
rng.shuffle(qs)
buckets, count = collections.defaultdict(list), collections.Counter()
for source, q in qs:
    ids = tok(HEAD + q + rng.choice(SUFFIX) + TAIL + "<|content_text|>", add_special_tokens=False)["input_ids"]
    if len(ids) > 100:
        continue
    buckets[len(ids)].append(ids)
    count[source] += 1
torch.save(dict(buckets), sys.argv[2])
print(dict(count), sum(count.values()))
