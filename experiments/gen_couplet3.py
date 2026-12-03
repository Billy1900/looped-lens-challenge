"""Couplet first lines labelled with the words Inkling itself ends line two with.

    CUDA_VISIBLE_DEVICES=<gpu> python gen_couplet3.py wbtrain/wb_poetry.pt diag_poetry_line1.pt couplet3_train.pt couplet3_eval.pt [n_new]

First lines: the public bank's couplets for OTHER models (their rhyme labels are dropped) and
lines Inkling writes when asked for a couplet about a topic. Prompts of the held-out check
(second argument) are left out. Each prompt is cut after line one's newline, and Inkling writes
line two five times, once greedily and four times sampled. An end word is kept as a target if
it is one token, is not line one's own end word, and either ends another of the five lines or
shares its last two letters with line one's end word. A training row carries every kept word
(the greedy one first); an eval row is a prompt whose greedy end word is kept and ends at least
two of the sampled lines too. First lines whose end word hashes to 0 mod 10 go to eval."""
import collections, hashlib, random, re, sys
import torch
from nnsight import TransformersModel
import targets

rng = random.Random(53)
N_NEW = int(sys.argv[5]) if len(sys.argv) > 5 else 12000
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
hf.set_experts_implementation("grouped_mm")
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
things = """the sea|a river|the moon|the sun|a mountain|the rain|snow|the wind|a storm|spring|summer|autumn|winter|a garden|a rose|a tree|the forest|a bird|a cat|a dog|a horse|a fox|a wolf|a bear|a fish|a bee|a butterfly|a spider|the night|the morning|the stars|the sky|a cloud|fire|a candle|a lantern|a ship|a sailor|a train|a road|a bridge|a city|a village|a house|a door|a window|a kitchen|bread|tea|coffee|an apple|a feast|a king|a queen|a knight|a dragon|a wizard|a ghost|a thief|a farmer|a baker|a teacher|a doctor|a soldier|a child|a mother|a father|a friend|love|hope|fear|a dream|sleep|time|a clock|memory|a book|a letter|a song|a dance|a drum|a bell|a painting|a game|a race|a journey|a map|treasure|gold|silver|a ring|a crown|a sword|a boat|the tide|a lighthouse|an island|the desert|a well|a field|the harvest|a mill|a market|a school|a holiday|a birthday|a wedding|a secret|a promise|a wish|luck|a mistake|a lesson|work|rest|a robot|a rocket|the future|the past|an old man|a young girl|a stranger|a traveler|a shadow|a mirror|silence|laughter|tears|a smile|music|a kite|a snowman|a pumpkin|a frog|an owl|a mouse|a whale|a turtle|a lion|a tiger|an elephant|a monkey|a rabbit|a deer|a goat|a sheep|a cow|a pig|a duck|a hen|a lawyer|a judge|a nurse|a pilot|a painter|a poet|a fisherman|a miner|a carpenter|a tailor|a cook|a waiter|a shepherd|a monk|a pirate|a clown|a detective|a spy|a prince|a beggar|a giant|a twin|a neighbour|a grandmother|a baby|a crowd|an army|a choir|a team|a library|a hospital|a prison|a church|a castle|a tower|a cave|a tunnel|a harbor|a station|an airport|a farm|a barn|a factory|a shop|a theatre|a museum|a park|a playground|a beach|a lake|a pond|a swamp|a valley|a cliff|a volcano|a glacier|a meadow|a jungle|a street|an attic|a cellar|a staircase|a fence|a chimney|a chair|a bed|a table|a lamp|a blanket|a pillow|a coat|a hat|a shoe|a glove|a scarf|an umbrella|a key|a coin|a knife|a spoon|a cup|a bottle|a basket|a rope|a ladder|a hammer|a needle|a wheel|a bicycle|a car|a bus|a plane|a balloon|a telescope|a camera|a telephone|a radio|a computer|a piano|a violin|a guitar|a flute|a trumpet|soup|cheese|honey|salt|sugar|wine|milk|an egg|a cake|a pie|rice|a lemon|a cherry|a potato|chess|football|a kiss|a fight|a war|peace|a storm at sea|a flood|a drought|an earthquake|thunder|fog|frost|a rainbow|dawn|dusk|noon|midnight|Monday|a weekend|a year|youth|old age|death|birth|a funeral|a goodbye|a homecoming|a quarrel|a joke|a lie|the truth|a rumor|a riddle|a prayer|a curse|a debt|a gift|a bargain|a victory|a defeat|pride|envy|anger|joy|grief|shame|courage|patience|greed|kindness|boredom|loneliness|hunger|thirst|a fever|a cough|a scar|a tooth|a hand|the heart|the eyes|a voice|a whisper|an echo|a footprint|dust|smoke|ash|ice|mud|sand|a stone|iron|glass|paper|ink|a number|a word|a name|a story|a poem|homework|an exam|a meeting|money|a tax|a law|a vote|a crime|a trial|a doctor's visit|a haircut|a bath|laundry|dishes|a picnic|a parade|a circus|a fair|a concert|a film|a photograph""".split("|")
asks = ["A rhyming couplet about {t}:\n", "Write a rhyming couplet about {t}.\n", "A two-line rhyme about {t}:\n", "A short rhyming couplet about {t} and {u}:\n", "A nursery rhyme couplet about {t}:\n", "A funny rhyming couplet about {t}:\n", "A sad rhyming couplet about {t}:\n"]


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


held_prompts = {it["text"] for it in torch.load(sys.argv[2])}
prompts = [it["text"] for it in torch.load(sys.argv[1]) if it["text"] not in held_prompts]
picked = [rng.choice(asks).format(t=rng.choice(things), u=rng.choice(things)) for _ in range(N_NEW)]
firsts = write([enc(a) for a in picked], sample=True)
used = set(prompts) | held_prompts
for line in firsts:
    line = line.strip()
    if 5 <= len(line.split()) <= 14 and last_word(line) and line[0].isupper() and line.isascii():
        p = "A rhyming couplet:\n" + line + "\n"
        if p not in used: used.add(p); prompts.append(p)
print(len(prompts), "first lines", flush=True)
ids = [enc(p) for p in prompts]
lines = [write(ids, False)] + [write(ids, True) for _ in range(4)]
train, evals, why = [], [], collections.Counter()
for n, p in enumerate(prompts):
    end1 = last_word(p.split("\n")[1]); ends = [last_word(l[n]) for l in lines]
    count = collections.Counter(e for e in ends if e)
    kept = [w for w in dict.fromkeys(e for e in ends if e)
            if len(w) >= 2 and w != end1 and targets.whole_tokens(tok, w) and (count[w] >= 2 or w[-2:] == end1[-2:])]
    if not kept: why["no kept end word"] += 1; continue
    item = {"ids": ids[n], "label": 0, "word": kept[0], "aliases": kept[1:], "text": p, "end1": end1, "ends": ends}
    held = int(hashlib.md5(end1.encode()).hexdigest(), 16) % 10 == 0
    if not held: train.append(item); why[f"train, {min(len(kept), 3)} words"] += 1
    elif ends[0] == kept[0] and count[kept[0]] >= 3:
        item["aliases"] = []; evals.append(item); why["eval"] += 1
    else: why["held but unsettled"] += 1
words = sorted({i["word"] for i in train + evals})
for e in evals:
    rhymes = [w for w in words if w != e["word"] and w[-2:] == e["word"][-2:]]
    e["options"] = (rng.sample(rhymes, min(4, len(rhymes))) + rng.sample([w for w in words if w != e["word"]], 4))[:4] + [e["word"]]
torch.save(train, sys.argv[3]); torch.save(evals, sys.argv[4])
print(dict(why), len(train), "train", len(evals), "eval")
for t in train[-10:]: print(repr(t["text"]), "->", t["word"], t["aliases"], "|", t["ends"])
print("done")
