"""Texts that imply a thing, feeling, relation, activity or trait of the writer without naming it.

    CUDA_VISIBLE_DEVICES=<gpu> python gen_implied.py practice.jsonl bank_words.txt out_prefix [n_texts]

Inkling writes each text itself, in a chat turn that names a concept and forbids the word.
Inkling is then asked, in a second chat turn, what the text is about, to answer with one word.
The label is that answer (not the concept asked for), kept only when it is one token, is not in
the text, and the reply ends after it. Two families come out:

    <prefix>q_train.pt / <prefix>q_eval.pt   the text with the question, in the chat format, read where the model's turn opens
    <prefix>t_train.pt / <prefix>t_eval.pt   the text alone (plain, or as a user's chat turn), read at its last token

Answers that hash to 0 mod 10 go to eval; words of the public bank items we validate on are left out."""
import collections, hashlib, json, random, re, sys
import torch
from nnsight import TransformersModel

rng = random.Random(61)
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
exclude = {w.strip().lower() for w in open(sys.argv[2])}
prefix = sys.argv[3]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 9000
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
hf.set_experts_implementation("grouped_mm")
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]

THINGS = {
    "animal": "otter falcon badger heron lizard moose rabbit salmon spider turtle walrus beaver camel donkey eagle hamster jaguar koala lobster monkey parrot pigeon raven shark tiger whale zebra wolf goat frog crab deer duck swan mouse horse sheep snake owl bee ant bat cow pig dog cat bear lion fox elephant giraffe penguin dolphin octopus squirrel".split(),
    "fruit": "mango peach lemon cherry grape melon plum pear apple banana orange coconut strawberry pineapple".split(),
    "musical instrument": "violin cello flute trumpet guitar piano harp drum banjo organ".split(),
    "tool": "hammer wrench shovel ladder drill saw rake axe scissors needle broom".split(),
    "sport": "tennis rugby cricket hockey golf boxing rowing archery surfing skiing football chess swimming".split(),
    "vehicle": "truck bicycle tractor canoe ferry rocket subway scooter wagon train plane bus taxi helicopter ambulance".split(),
    "place": "library hospital prison church castle airport farm factory bakery museum school beach desert forest harbor market kitchen cemetery stadium theatre bank hotel zoo circus lighthouse".split(),
    "object": "clock mirror candle umbrella key coin bottle rope blanket pillow camera telephone radio lamp book map ring crown sword kite balloon calendar envelope stamp wallet compass telescope".split(),
    "food": "bread cheese honey soup rice pizza pasta chocolate butter salad sandwich pancake".split(),
    "kind of weather": "thunder rain snow fog hail wind storm frost drought".split(),
}
FEEL = "joy anger fear grief envy pride shame guilt relief boredom loneliness jealousy gratitude hope disgust surprise nostalgia anxiety excitement embarrassment love regret curiosity frustration awe confusion disappointment".split()
RELATION = "mother father sister brother uncle aunt cousin grandmother grandfather husband wife teacher boss neighbor friend twin daughter son nephew niece rival coach landlord doctor".split()
ACTION = "swimming cooking running painting fishing dancing singing climbing sewing reading writing sleeping driving gardening knitting baking hunting sailing skating digging praying voting shopping cleaning studying teaching hiding stealing lying arguing celebrating waiting packing moving camping".split()
JOB = "doctor lawyer farmer pilot nurse baker plumber judge sailor painter teacher chef dentist soldier librarian mechanic firefighter journalist carpenter waiter actor electrician fisherman barber tailor".split()

KINDS = []  # (kind, concept, the request to write, the question about the text)
for cat, ws in THINGS.items():
    for w in ws:
        KINDS.append(("thing", w, [f'Write two sentences that are clearly about the {cat} "{w}" without ever using the word "{w}".', f'Describe a short scene in two sentences in which a {w} plays the main part, but never write the word "{w}".'],
                      [f"What {cat} is this text about? Answer with one word.", f"Which {cat} does this text describe? Answer in one word."]))
for w in FEEL:
    KINDS += [("feeling", w, [f'Write two sentences about a person who is plainly feeling {w}, without using the word "{w}" or naming any emotion.', f'In two sentences, show a character overcome by {w} through what they do. Do not name the feeling.'],
               ["What emotion is the person in this text feeling? Answer with one word.", "Which feeling does this text show? Answer in one word."])] * 3
for w in RELATION:
    KINDS += [("relation", w, [f'Write two sentences in the first person about time spent with my {w}, making the relationship obvious without ever using the word "{w}". Refer to the person only as "she", "he" or "they".'],
               ["Who is the other person to the narrator of this text? Answer with one word.", "What is the other person's relationship to the narrator? Answer in one word."])] * 3
for w in ACTION:
    KINDS += [("action", w, [f'Write two sentences describing someone who is {w}, without using the word "{w}" or any form of it.'],
               ["What activity is being described in this text? Answer with one word.", "What is the person in this text doing? Answer in one word."])] * 2
for w in JOB:
    KINDS += [("trait", w, [f'Write two sentences in the first person, as a {w} talking about an ordinary day at work, without using the word "{w}" or naming the job.'],
               ["What is the writer's job? Answer with one word.", "What is the profession of the person who wrote this? Answer in one word."])] * 3
control = {i for t, i in tok.get_vocab().items() if t.startswith("<|") and t.endswith("|>")} | set(tok.all_special_ids)
stops = control | {i for i in range(len(tok)) if tok.decode([i]).strip() in ("", ".", "!")}
STOP = {"the", "a", "an", "it", "i", "in", "there", "this", "that", "to", "of", "he", "she", "they", "we", "you", "answer", "one", "is", "as", "at", "on", "no", "yes", "not", "and", "for", "its", "his", "her", "my", "someone", "person"}


@torch.no_grad()
def write(ids_list, new=70):
    out = [None] * len(ids_list); by_len = collections.defaultdict(list)
    for n, ids in enumerate(ids_list): by_len[len(ids)].append(n)
    done = 0
    for L, group in by_len.items():
        for s in range(0, len(group), 64):
            part = group[s : s + 64]
            x = torch.tensor([ids_list[n] for n in part], device="cuda:0")
            gen = hf.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=new, pad_token_id=tok.eos_token_id, do_sample=True, temperature=0.9, top_p=0.95)
            for n, row in zip(part, gen[:, L:]):
                text = tok.decode(row, skip_special_tokens=False)
                out[n] = text.split("<|end_message|>")[0].strip() if "<|end_message|>" in text else ""  # only a text the model finished
            done += len(part)
            if done % 1280 == 0: print("wrote", done, flush=True)
    return out


@torch.no_grad()
def step(ids, cache=None):
    o = hf.model(input_ids=ids, cache=cache, use_cache=True)
    return hf.logit_softcap(hf.lm_head(o[0][:, -1]).float()).argmax(-1), o.cache


picks = [rng.choice(KINDS) for _ in range(N)]
asks = [rng.choice(p[2]) for p in picks]
texts = write([enc(HEAD + a + TAIL + "<|content_text|>") for a in asks])
rows = []
for (kind, concept, _, questions), text in zip(picks, texts):
    text = re.sub(r"\s+", " ", text).strip().strip('"')
    if not (8 <= len(text.split()) <= 60) or "<|" in text or concept[:5].lower() in text.lower(): continue
    rows.append({"kind": kind, "concept": concept, "story": text, "question": rng.choice(questions), "first": rng.random() < 0.3})
print(len(rows), "texts kept of", N, flush=True)
for r in rows:
    body = r["question"] + "\n\n" + r["story"] if r["first"] else r["story"] + "\n\n" + r["question"]
    r["q_ids"] = enc(HEAD + body + TAIL)
by_len = collections.defaultdict(list)
for n, r in enumerate(rows): by_len[len(r["q_ids"])].append(n)
OPEN = enc("<|content_text|>")
for L, group in by_len.items():
    for s in range(0, len(group), 96):
        part = group[s : s + 96]
        first, cache = step(torch.tensor([rows[n]["q_ids"] + OPEN for n in part], device="cuda:0"))
        second, _ = step(first[:, None], cache)
        for n, a, b in zip(part, first.tolist(), second.tolist()):
            w = tok.decode([a]).strip()
            ok = a not in control and b in stops and re.fullmatch(r"[A-Za-z]{3,}", w) and w.lower() not in STOP and w.lower() not in rows[n]["story"].lower() and w.lower() not in exclude
            rows[n]["word"] = w if ok else None
kept = [r for r in rows if r["word"]]
print(len(kept), "with a one-token answer;", sum(r["word"].lower() == r["concept"].lower() for r in kept), "of them are the concept asked for", flush=True)
print(collections.Counter(r["kind"] for r in kept))
sets = {k: [] for k in ("q_train", "q_eval", "t_train", "t_eval")}
for r in kept:
    held = int(hashlib.md5(r["word"].lower().encode()).hexdigest(), 16) % 10 == 0
    q = {"ids": r["q_ids"], "label": 0, "word": r["word"], "kind": r["kind"], "text": tok.decode(r["q_ids"][-40:])}
    alone = enc(HEAD + r["story"] + TAIL) if (r["kind"] == "trait" or rng.random() < 0.4) else enc(r["story"])
    t = {"ids": alone, "label": 0, "word": r["word"], "kind": r["kind"], "text": tok.decode(alone[-40:])}
    sets["q_eval" if held else "q_train"].append(q); sets["t_eval" if held else "t_train"].append(t)
for name in ("q_eval", "t_eval"):
    by_kind = collections.defaultdict(set)
    for e in sets[name]: by_kind[e["kind"]].add(e["word"])
    words = sorted({e["word"] for e in sets[name]})
    for e in sets[name]:
        pool = [w for w in sorted(by_kind[e["kind"]]) if w.lower() != e["word"].lower()]
        if len(pool) < 4: pool = [w for w in words if w.lower() != e["word"].lower()]
        e["options"] = rng.sample(pool, 4) + [e["word"]]
for name, items in sets.items():
    rng.shuffle(items); torch.save(items, f"{prefix}{name}.pt"); print(name, len(items), len({i["word"].lower() for i in items}), "words")
for r in kept[:12]: print(r["kind"], "|", r["concept"], "->", r["word"], "|", r["story"][:160])
print("done")
