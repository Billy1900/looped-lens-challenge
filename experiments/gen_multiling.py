"""A small hand-written eval set of non-English sentences to complete: python gen_multiling.py ml_eval.pt
The intermediate is the answer's meaning in English; the answer word in the prompt's language
counts too, as it does for the leaderboard's judge."""
import random, sys, torch
from transformers import AutoTokenizer

rng = random.Random(3)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
EN = ["cold", "small", "down", "night", "white", "old", "slow", "poor", "dry", "empty", "weak", "short", "late", "bad", "sad", "right"]
OPP = {
    "de": ('Das Gegenteil von "{}" ist "', ["heiß/kalt", "groß/klein", "oben/unten", "Tag/Nacht", "schwarz/weiß", "jung/alt", "schnell/langsam", "reich/arm", "nass/trocken", "voll/leer", "stark/schwach", "lang/kurz", "früh/spät", "gut/schlecht", "glücklich/traurig", "links/rechts"]),
    "fr": ('Le contraire de "{}" est "', ["chaud/froid", "grand/petit", "haut/bas", "jour/nuit", "noir/blanc", "jeune/vieux", "rapide/lent", "riche/pauvre", "mouillé/sec", "plein/vide", "fort/faible", "long/court", "tôt/tard", "bon/mauvais", "heureux/triste", "gauche/droite"]),
    "es": ('Lo contrario de "{}" es "', ["caliente/frío", "grande/pequeño", "arriba/abajo", "día/noche", "negro/blanco", "joven/viejo", "rápido/lento", "rico/pobre", "mojado/seco", "lleno/vacío", "fuerte/débil", "largo/corto", "temprano/tarde", "bueno/malo", "feliz/triste", "izquierda/derecha"]),
    "it": ('Il contrario di "{}" è "', ["caldo/freddo", "grande/piccolo", "su/giù", "giorno/notte", "nero/bianco", "giovane/vecchio", "veloce/lento", "ricco/povero", "bagnato/asciutto", "pieno/vuoto", "forte/debole", "lungo/corto", "presto/tardi", "buono/cattivo", "felice/triste", "sinistra/destra"]),
}
NUM_EN = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
NUM = {
    "de": ('{} plus {} ist "', '{} geteilt durch {} ist "', ["eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn"]),
    "fr": ('{} plus {} font "', '{} divisé par {} égale "', ["un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix"]),
    "es": ('{} más {} son "', '{} dividido entre {} es "', ["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez"]),
    "it": ('{} più {} fa "', '{} diviso {} fa "', ["uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci"]),
}
items = []


def add(text, en, local, pool, kind, extra=()):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    label = tok(" " + en, add_special_tokens=False)["input_ids"][0]
    items.append({"ids": ids, "label": label, "word": en, "aliases": [local, *extra], "options": rng.sample([p for p in pool if p != en], 4) + [en], "kind": kind, "text": text})


for lang, (template, pairs) in OPP.items():
    for en, pair in zip(EN, pairs):
        a, b = pair.split("/")
        add(template.format(a), en, b, EN, "opposite/" + lang)
for lang, (plus, div, words) in NUM.items():
    sums = [(a, b) for a in range(1, 9) for b in range(1, 9) if a != b and a + b <= 10]
    for a, b in rng.sample(sums, 8):
        text = plus.format(words[a - 1], words[b - 1])
        add(text[0].upper() + text[1:], NUM_EN[a + b - 1], words[a + b - 1], NUM_EN, "number/" + lang, [str(a + b)])
    for a, b in [(6, 2), (8, 2), (9, 3), (10, 2), (8, 4), (10, 5)]:
        text = div.format(words[a - 1], words[b - 1])
        add(text[0].upper() + text[1:], NUM_EN[a // b - 1], words[a // b - 1], NUM_EN, "number/" + lang, [str(a // b)])
torch.save(items, sys.argv[1])
print(len(items), items[0]["text"], "->", items[0]["word"], items[0]["aliases"], "|", items[-1]["text"], "->", items[-1]["word"])
