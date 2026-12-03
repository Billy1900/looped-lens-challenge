"""Two-step "Fact: ..." prompts whose label is the silent middle step (the bridge).

    python gen_multihop.py hop_train.pt hop_eval.pt

"Fact: The capital of the country where the Louvre is located is " has the bridge France: the
prompt never writes it and the model does not write it next. First steps come from the public
CounterFact dataset (subject, relation, object) and from a few closed sets written here
(elements, months, days, planets, numbers); the second step is a property of the bridge whose
value this file never needs. Only bridges that are one token are kept. Subjects are split by a
hash, so eval subjects are never trained on.
"""
import hashlib, random, sys, collections
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

rng = random.Random(21)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")


def one_token(word):
    ids = tok(" " + word, add_special_tokens=False)["input_ids"]
    return ids[0] if len(ids) == 1 else None


FIRST = {  # relation -> (bridge type, descriptions of the bridge)
    "P17": ("country", ["the country where {} is located", "the country that {} is in"]),
    "P27": ("country", ["the country that {} is a citizen of", "the home country of {}"]),
    "P495": ("country", ["the country where {} was created", "the country that {} comes from"]),
    "P30": ("continent", ["the continent where {} lies", "the continent that {} belongs to"]),
    "P103": ("language", ["the native language of {}", "the mother tongue of {}"]),
    "P1412": ("language", ["the language spoken by {}", "the language that {} used"]),
    "P364": ("language", ["the original language of {}"]),
    "P407": ("language", ["the language that {} was written in"]),
    "P19": ("city", ["the city where {} was born", "the birthplace of {}"]),
    "P20": ("city", ["the city where {} died"]),
    "P159": ("city", ["the city where {} has its headquarters"]),
    "P740": ("city", ["the city where {} was formed"]),
    "P641": ("sport", ["the sport played by {}", "the sport that {} is known for"]),
    "P1303": ("instrument", ["the instrument played by {}", "the instrument that {} is famous for"]),
    "P106": ("occupation", ["the profession of {}", "the occupation of {}"]),
    "P176": ("company", ["the company that makes {}", "the manufacturer of {}"]),
    "P178": ("company", ["the company that developed {}"]),
    "P108": ("company", ["the employer of {}"]),
    "P140": ("religion", ["the religion of {}", "the religion that {} follows"]),
    "P136": ("genre", ["the genre of music played by {}"]),
    "P413": ("position", ["the position played by {}"]),
}
SECOND = {  # bridge type -> properties of the bridge, each with a slot for its description
    "country": ["The capital of {} is", "The currency used in {} is the", "The main language of {} is", "The largest city in {} is", "The continent of {} is", "The international dialling code of {} is +", "The colours on the flag of {} are", "The head of state of {} is the", "The internet domain of {} ends in ."],
    "continent": ["The largest country in {} is", "The longest river in {} is the", "The highest mountain in {} is", "The number of countries in {} is about"],
    "language": ["The word for 'hello' in {} is", "The word for 'water' in {} is", "The script used to write {} is", "The country where {} originated is", "The word for 'thank you' in {} is", "The number of speakers of {} is about"],
    "city": ["The country that contains {} is", "The river that flows through {} is the", "The main airport of {} is called", "The population of {} is about", "The football club based in {} is"],
    "sport": ["The number of players on a team in {} is", "The playing area used in {} is called a", "The governing body of {} is", "The object struck in {} is a"],
    "instrument": ["The family of instruments that includes {} is", "The material that {} is mostly made of is", "The part of the body used to play {} is the"],
    "occupation": ["The usual workplace of someone in {} is a", "The main tool used in {} is a"],
    "company": ["The country where {} is headquartered is", "The founder of {} is", "The best-known product of {} is the", "The chief executive of {} is"],
    "religion": ["The holy book of {} is the", "The place of worship in {} is called a", "The founder of {} is"],
    "genre": ["The instrument most typical of {} is the", "The decade when {} emerged is the"],
    "position": ["The sport in which {} exists is", "The number of players in {} on a team is"],
}
ELEMENTS = [("hydrogen", "H"), ("helium", "He"), ("lithium", "Li"), ("carbon", "C"), ("nitrogen", "N"), ("oxygen", "O"), ("fluorine", "F"), ("neon", "Ne"), ("sodium", "Na"), ("magnesium", "Mg"), ("aluminium", "Al"), ("silicon", "Si"), ("phosphorus", "P"), ("sulfur", "S"), ("chlorine", "Cl"), ("argon", "Ar"), ("potassium", "K"), ("calcium", "Ca"), ("titanium", "Ti"), ("chromium", "Cr"), ("iron", "Fe"), ("cobalt", "Co"), ("nickel", "Ni"), ("copper", "Cu"), ("zinc", "Zn"), ("silver", "Ag"), ("tin", "Sn"), ("iodine", "I"), ("platinum", "Pt"), ("gold", "Au"), ("mercury", "Hg"), ("lead", "Pb"), ("uranium", "U")]
NUMBER = {"hydrogen": 1, "helium": 2, "lithium": 3, "carbon": 6, "nitrogen": 7, "oxygen": 8, "fluorine": 9, "neon": 10, "sodium": 11, "magnesium": 12, "aluminium": 13, "silicon": 14, "phosphorus": 15, "sulfur": 16, "chlorine": 17, "argon": 18, "potassium": 19, "calcium": 20, "titanium": 22, "chromium": 24, "iron": 26, "cobalt": 27, "nickel": 28, "copper": 29, "zinc": 30, "silver": 47, "tin": 50, "iodine": 53, "platinum": 78, "gold": 79, "mercury": 80, "lead": 82, "uranium": 92}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"]
closed = []  # (bridge, type, description of the bridge)
for name, sym in ELEMENTS:
    closed += [(name, "element", f"the element with atomic number {NUMBER[name]}"), (name, "element", f"the element with the chemical symbol {sym}"), (name, "element", f"the element whose atoms have {NUMBER[name]} protons")]
for i, m in enumerate(MONTHS):
    closed += [(m, "month", f"month number {i + 1}"), (m, "month", f"the {ORD[i]} month of the year"), (m, "month", f"the month after {MONTHS[i - 1]}"), (m, "month", f"the month before {MONTHS[(i + 1) % 12]}")]
for i, d in enumerate(DAYS):
    closed += [(d, "day", f"the day after {DAYS[i - 1]}"), (d, "day", f"the day before {DAYS[(i + 1) % 7]}"), (d, "day", f"the {ORD[i]} day of the week, counting from Monday")]
for i, p in enumerate(PLANETS):
    closed += [(p, "planet", f"the {ORD[i]} planet from the sun"), (p, "planet", f"the planet after {PLANETS[i - 1]}" if i else "the planet closest to the sun")]
SECOND.update({
    "element": ["The chemical symbol for {} is", "The atomic number of {} is", "The state at room temperature of {} is", "The colour of {} is", "The group of the periodic table that holds {} is"],
    "month": ["The number of days in {} is", "The season in which {} falls in the northern hemisphere is", "The month that follows {} is", "The birthstone of {} is", "The zodiac sign that begins in {} is"],
    "day": ["The day that follows {} is", "The number of letters in {} is", "The day two days after {} is"],
    "planet": ["The number of moons of {} is", "The planet that comes after {} is", "The colour of {} is", "The length of a year on {} is about"],
})
SHAPES = ["Fact: {}", "Fact: {}", "Fact: {}", "{}", "It is a fact that {}"]
rows = []
cf = load_dataset("azhx/counterfact", split="train")
for r in cf["requested_rewrite"]:
    if r["relation_id"] not in FIRST:
        continue
    kind, descs = FIRST[r["relation_id"]]
    bridge = r["target_true"]["str"]
    label = one_token(bridge)
    if label is None:
        continue
    for desc in descs:
        for prop in rng.sample(SECOND[kind], min(2, len(SECOND[kind]))):
            rows.append((bridge, label, kind, r["subject"], prop.format(desc.format(r["subject"]))))
for bridge, kind, desc in closed:
    label = one_token(bridge)
    if label is None:
        continue
    for prop in SECOND[kind]:
        for _ in range(6):
            rows.append((bridge, label, kind, desc, prop.format(desc)))
rng.shuffle(rows)
by_kind = collections.defaultdict(set)
for bridge, label, kind, subject, sentence in rows:
    by_kind[kind].add(bridge)
train, evals = [], []
for bridge, label, kind, subject, sentence in rows:
    shape = rng.choice(SHAPES)
    text = shape.format(sentence if shape.startswith("{}") or shape.startswith("Fact") else sentence[0].lower() + sentence[1:]) + rng.choice([" ", ""])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > 64:
        continue
    item = {"ids": ids, "label": label, "word": bridge, "kind": kind, "text": text}
    held = int(hashlib.md5(subject.encode()).hexdigest(), 16) % 10 == 0 and kind not in ("element", "month", "day", "planet")
    if held:
        others = sorted(by_kind[kind] - {bridge})
        if len(others) >= 4:
            item["options"] = rng.sample(others, 4) + [bridge]
            evals.append(item)
    else:
        train.append(item)
evals = evals[:2000]
torch.save(train, sys.argv[1]); torch.save(evals, sys.argv[2])
print(len(train), "train,", len(evals), "eval;", collections.Counter(t["kind"] for t in train))
for e in evals[:5]:
    print(repr(e["text"]), "->", e["word"])
