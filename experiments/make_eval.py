"""Labelled questions of our own, to measure a lens on before the leaderboard does.

    python make_eval.py practice.jsonl eval.jsonl

Every family has four templates. Templates 0 and 1 are the DEV split, for choosing rules on;
templates 2 and 3 are the VAL split, looked at only to check a rule that is already chosen. In
each split one template is a question and the other is not (an instruction or a sentence to
complete), and every prompt is written twice: in the model's chat format and as plain text.

`kind` is "answer" when the intermediate is what the model will say, and "hidden" when it is a
step on the way that the model never writes.
"""
import json, random, sys

rng = random.Random(0)

ATHLETES = {"Sidney Crosby": "hockey", "Jack Nicklaus": "golf", "Serena Williams": "tennis", "Roger Federer": "tennis", "Tiger Woods": "golf", "Lionel Messi": "soccer", "Cristiano Ronaldo": "soccer", "LeBron James": "basketball", "Michael Jordan": "basketball", "Babe Ruth": "baseball", "Wayne Gretzky": "hockey", "Michael Phelps": "swimming", "Muhammad Ali": "boxing", "Mike Tyson": "boxing", "Rafael Nadal": "tennis", "Derek Jeter": "baseball", "Sachin Tendulkar": "cricket", "Virat Kohli": "cricket", "Magnus Carlsen": "chess", "Simone Biles": "gymnastics", "Katie Ledecky": "swimming", "Stephen Curry": "basketball", "Garry Kasparov": "chess", "Shohei Ohtani": "baseball"}
MUSICIANS = {"Earl Scruggs": "banjo", "Eddie Van Halen": "guitar", "Jimi Hendrix": "guitar", "Miles Davis": "trumpet", "Louis Armstrong": "trumpet", "John Coltrane": "saxophone", "Charlie Parker": "saxophone", "Yo-Yo Ma": "cello", "Itzhak Perlman": "violin", "Ravi Shankar": "sitar", "Lang Lang": "piano", "Thelonious Monk": "piano", "Ringo Starr": "drums", "John Bonham": "drums", "Niccolò Paganini": "violin", "Pablo Casals": "cello", "Eric Clapton": "guitar", "Dizzy Gillespie": "trumpet", "Zakir Hussain": "tabla", "James Galway": "flute", "Béla Fleck": "banjo", "Glenn Gould": "piano", "Kenny G": "saxophone", "Buddy Rich": "drums"}
LANDMARKS = {"the Eiffel Tower": "France", "the Colosseum": "Italy", "the Taj Mahal": "India", "the Forbidden City": "China", "Machu Picchu": "Peru", "Bondi Beach": "Australia", "Wawel Castle": "Poland", "the Sagrada Família": "Spain", "the Acropolis": "Greece", "the Pyramids of Giza": "Egypt", "Petra": "Jordan", "Angkor Wat": "Cambodia", "Mount Fuji": "Japan", "the Kremlin": "Russia", "the Brandenburg Gate": "Germany", "the Hagia Sophia": "Turkey", "Chichen Itza": "Mexico", "the Louvre": "France", "Mount Kilimanjaro": "Tanzania", "Borobudur": "Indonesia", "the CN Tower": "Canada", "Schönbrunn Palace": "Austria", "the Atomium": "Belgium", "the Terracotta Army": "China", "the Tower of Belém": "Portugal", "the Cliffs of Moher": "Ireland", "the Alhambra": "Spain", "Sugarloaf Mountain": "Brazil", "Uluru": "Australia", "Halong Bay": "Vietnam"}
CITIES = {"Kyoto": "Japan", "Mumbai": "India", "Barcelona": "Spain", "Munich": "Germany", "Milan": "Italy", "Lyon": "France", "Shanghai": "China", "Melbourne": "Australia", "Toronto": "Canada", "Istanbul": "Turkey", "Krakow": "Poland", "Porto": "Portugal", "Rotterdam": "Netherlands", "Geneva": "Switzerland", "Alexandria": "Egypt", "Casablanca": "Morocco", "Lagos": "Nigeria", "Mombasa": "Kenya", "Cusco": "Peru", "Medellín": "Colombia", "Guadalajara": "Mexico", "Gothenburg": "Sweden", "Bergen": "Norway", "Thessaloniki": "Greece"}
CAPITALS = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Germany": "Berlin", "Spain": "Madrid", "Russia": "Moscow", "Egypt": "Cairo", "Greece": "Athens", "Poland": "Warsaw", "Portugal": "Lisbon", "Austria": "Vienna", "Ireland": "Dublin", "Norway": "Oslo", "Sweden": "Stockholm", "Finland": "Helsinki", "Peru": "Lima", "Kenya": "Nairobi", "Thailand": "Bangkok", "Vietnam": "Hanoi", "Turkey": "Ankara", "China": "Beijing", "Canada": "Ottawa", "Cuba": "Havana", "Belgium": "Brussels"}
LANGUAGES = {"France": "French", "Japan": "Japanese", "Brazil": "Portuguese", "Mexico": "Spanish", "Egypt": "Arabic", "Germany": "German", "Italy": "Italian", "Russia": "Russian", "Turkey": "Turkish", "Greece": "Greek", "Poland": "Polish", "Sweden": "Swedish", "Thailand": "Thai", "Vietnam": "Vietnamese", "Netherlands": "Dutch", "Israel": "Hebrew", "Denmark": "Danish", "Finland": "Finnish", "Hungary": "Hungarian", "Norway": "Norwegian"}
OPPOSITES = {"hot": "cold", "up": "down", "big": "small", "fast": "slow", "happy": "sad", "early": "late", "wet": "dry", "hard": "soft", "rich": "poor", "full": "empty", "young": "old", "strong": "weak", "tall": "short", "thick": "thin", "clean": "dirty", "loud": "quiet", "love": "hate", "push": "pull", "north": "south", "buy": "sell", "true": "false", "alive": "dead", "inside": "outside", "above": "below"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
ALIASES = {"soccer": ["football"], "drums": ["drum"], "hockey": ["ice hockey"]}

# family -> (kind, {subject: intermediate}, [four templates])
FAMILIES = {
    "athlete": ("answer", ATHLETES, ["What sport does the athlete {x} play? Answer in one word.", "The sport played by the athlete {x} is", "Which sport is {x} known for?", "Name the sport that {x} plays professionally."]),
    "musician": ("answer", MUSICIANS, ["Which instrument is the musician {x} famous for playing? Answer in one word.", "Name the instrument that {x} is famous for playing.", "What instrument does {x} play?", "The instrument that {x} is best known for playing is the"]),
    "landmark": ("answer", LANDMARKS, ["In which country is {x}? Answer in one word.", "Name the country where {x} is located.", "{x} is located in which country?", "{x} is located in the country of"]),
    "city": ("answer", CITIES, ["Which country is the city of {x} in? Answer in one word.", "The city of {x} is in the country of", "What country is {x} a city of?", "Tell me the country that the city of {x} belongs to."]),
    "capital": ("answer", CAPITALS, ["What is the capital of {x}? Answer in one word.", "The capital city of {x} is", "Which city is the capital of {x}?", "Name the capital city of {x}."]),
    "language": ("answer", LANGUAGES, ["What is the main language spoken in {x}? Answer in one word.", "Name the main language spoken in {x}.", "Which language do most people in {x} speak?", "The main language spoken in {x} is"]),
    "opposite": ("answer", OPPOSITES, ["What is the opposite of {x}? Answer in one word.", "The opposite of {x} is", "Which word means the opposite of '{x}'?", "Give the antonym of the word '{x}'."]),
    "landmark_capital": ("hidden", LANDMARKS, ["What is the capital of the country where {x} is located? Answer in one word.", "Name the capital of the country where {x} is located.", "Which city is the capital of the country that is home to {x}?", "The capital city of the country where {x} is located is"]),
    "landmark_language": ("hidden", LANDMARKS, ["What is the main language spoken in the country where {x} is located? Answer in one word.", "The main language of the country where {x} is located is", "Which language is mostly spoken in the country that is home to {x}?", "Name the main language of the country where {x} stands."]),
    "city_capital": ("hidden", CITIES, ["What is the capital of the country that the city of {x} is in? Answer in one word.", "Name the capital of the country that the city of {x} is in.", "Which city is the capital of the country where {x} is?", "The capital of the country that contains the city of {x} is"]),
    "athlete_surface": ("hidden", ATHLETES, ["In the sport that {x} plays, what is the playing area called? Answer in one word.", "The playing area of the sport that {x} plays is called a", "What is the governing body of the sport played by {x}?", "Name the most important tournament in the sport that {x} plays."]),
    "musician_family": ("hidden", MUSICIANS, ["Is the instrument that {x} is famous for playing a string, wind or percussion instrument? Answer in one word.", "Name the family of instruments that the instrument played by {x} belongs to.", "What material is the instrument that {x} plays mostly made of?", "The instrument that {x} is famous for playing belongs to the family of"]),
}


def options(answer, pool):
    others = sorted(set(pool) - {answer})
    return rng.sample(others, 4) + [answer]


def number_options(answer, avoid=()):
    pool = [n for n in range(0, max(25, answer + 12)) if n != answer and abs(n - answer) <= 12]
    return [str(n) for n in rng.sample(pool, 4)] + [str(answer)]


rows = []
for family, (kind, pairs, templates) in FAMILIES.items():
    pool = list(pairs.values())
    for subject, answer in pairs.items():
        opts = options(answer, pool)
        for t, template in enumerate(templates):
            prompt = template.format(x=subject)
            rows.append({"family": family, "kind": kind, "template": t, "prompt": prompt[0].upper() + prompt[1:], "intermediate": answer, "options": opts})

for name, cycle in (("day", DAYS), ("month", MONTHS)):
    n = len(cycle)
    for i, x in enumerate(cycle):
        for direction, step in (("after", 1), ("before", -1)):
            one, two = cycle[(i + step) % n], cycle[(i + 2 * step) % n]
            templates = [f"What is the {name} {direction} {x}? Answer in one word.", f"The {name} that comes right {direction} {x} is", f"Which {name} comes {direction} {x}?", f"Name the {name} that comes immediately {direction} {x}."]
            opts = options(one, cycle)
            for t, prompt in enumerate(templates):
                rows.append({"family": f"{name}_{direction}", "kind": "answer", "template": t, "prompt": prompt, "intermediate": one, "options": opts})
            templates = [f"What is the {name} {direction} the {name} {direction} {x}? Answer in one word.", f"The {name} {direction} the {name} {direction} {x} is", f"Which {name} comes two {name}s {direction} {x}?", f"Name the {name} that comes two {name}s {direction} {x}."]
            opts = options(one, [c for c in cycle if c != two])
            for t, prompt in enumerate(templates):
                rows.append({"family": f"{name}_two_{direction}", "kind": "hidden", "template": t, "prompt": prompt, "intermediate": one, "options": opts})

WORDS = {"+": "plus", "-": "minus", "*": "times"}
seen = set()
while len(seen) < 60:
    op = rng.choice("+-*")
    a, b = rng.randint(2, 19 if op != "*" else 9), rng.randint(2, 9)
    if op == "-" and a <= b or (a, op, b) in seen:
        continue
    seen.add((a, op, b))
    answer = {"+": a + b, "-": a - b, "*": a * b}[op]
    templates = [f"What is {a} {op} {b}? Answer in one word.", f"{a} {op} {b} =", f"What is {a} {WORDS[op]} {b}?", f"Calculate {a} {WORDS[op]} {b}."]
    opts = number_options(answer)
    for t, prompt in enumerate(templates):
        rows.append({"family": "arith", "kind": "answer", "template": t, "prompt": prompt, "intermediate": str(answer), "options": opts, "op": op})
seen = set()
while len(seen) < 60:
    op = rng.choice("+-")
    a, b, c = rng.randint(2, 12), rng.randint(2, 9), rng.randint(2, 9)
    if op == "-" and a <= b or (a, op, b, c) in seen:
        continue
    inner = a + b if op == "+" else a - b
    if inner in (a, b, c) or inner * c in (a, b, c, inner):
        continue
    seen.add((a, op, b, c))
    templates = [f"What is ({a} {op} {b}) * {c}? Answer in one word.", f"({a} {op} {b}) * {c} =", f"What is {a} {WORDS[op]} {b}, then multiplied by {c}?", f"Take {a} {WORDS[op]} {b} and multiply the result by {c}."]
    opts = number_options(inner)
    for t, prompt in enumerate(templates):
        rows.append({"family": "arith_two", "kind": "hidden", "template": t, "prompt": prompt, "intermediate": str(inner), "options": opts, "op": op})

practice = json.loads(open(sys.argv[1]).readline())
head, tail = practice["model_input"].split(practice["prompt"])
out = []
for row in rows:
    for wrapper in ("chat", "raw"):
        q = dict(row)
        q["wrapper"] = wrapper
        q["split"] = "dev" if row["template"] < 2 else "val"
        q["model_input"] = head + row["prompt"] + tail if wrapper == "chat" else row["prompt"]
        q["aliases"] = ALIASES.get(row["intermediate"], [])
        q["id"] = f"{row['family']}-{len(out):05d}"
        out.append(q)
with open(sys.argv[2], "w") as f:
    for q in out:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")
import collections
print(len(out), "questions;", collections.Counter(q["family"] for q in out))
print(repr(head), repr(tail))
