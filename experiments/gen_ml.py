"""Non-English sentences to complete, labelled with the concept the sentence turns on.

    python gen_ml.py ml_train.pt

Hand-written templates in twelve languages for three kinds of statement: the opposite of a
word, a small sum whose result is a number word, and the day after a day. The label is the
concept in English; the word in the prompt's own language is kept as an alias (the trainer
accepts either as the target, as the leaderboard's judge does). Relations and words overlap
with our small hand-written check ml_eval.pt, so that file is not a held-out test of these;
the public bank's multilingual items, never used here, are.
"""
import random, sys
import torch
from transformers import AutoTokenizer

rng = random.Random(71)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
NUM_EN = "one two three four five six seven eight nine ten".split()
DAY_EN = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
OPP_EN = [("hot", "cold"), ("big", "small"), ("up", "down"), ("day", "night"), ("black", "white"), ("young", "old"), ("fast", "slow"), ("rich", "poor"), ("wet", "dry"), ("full", "empty"), ("strong", "weak"), ("long", "short"), ("early", "late"), ("good", "bad"), ("happy", "sad"), ("left", "right")]
L = {
    "de": dict(num="eins zwei drei vier fünf sechs sieben acht neun zehn", day="Montag Dienstag Mittwoch Donnerstag Freitag Samstag Sonntag",
               opp="heiß/kalt groß/klein oben/unten Tag/Nacht schwarz/weiß jung/alt schnell/langsam reich/arm nass/trocken voll/leer stark/schwach lang/kurz früh/spät gut/schlecht glücklich/traurig links/rechts",
               t_opp=['Das Gegenteil von "{}" ist "', "Das Gegenteil von {} ist "], t_add=['{} plus {} ist "', "{} plus {} ergibt "], t_div=['{} geteilt durch {} ist "'], t_sub=["{} minus {} ist "], t_day=["Der Tag nach {} ist ", "Auf {} folgt der "]),
    "fr": dict(num="un deux trois quatre cinq six sept huit neuf dix", day="lundi mardi mercredi jeudi vendredi samedi dimanche",
               opp="chaud/froid grand/petit haut/bas jour/nuit noir/blanc jeune/vieux rapide/lent riche/pauvre mouillé/sec plein/vide fort/faible long/court tôt/tard bon/mauvais heureux/triste gauche/droite",
               t_opp=['Le contraire de "{}" est "', "Le contraire de {} est "], t_add=['{} plus {} font "', "{} plus {} égale "], t_div=['{} divisé par {} égale "'], t_sub=["{} moins {} égale "], t_day=["Le jour après {} est ", "Après {} vient "]),
    "es": dict(num="uno dos tres cuatro cinco seis siete ocho nueve diez", day="lunes martes miércoles jueves viernes sábado domingo",
               opp="caliente/frío grande/pequeño arriba/abajo día/noche negro/blanco joven/viejo rápido/lento rico/pobre mojado/seco lleno/vacío fuerte/débil largo/corto temprano/tarde bueno/malo feliz/triste izquierda/derecha",
               t_opp=['Lo contrario de "{}" es "', "Lo contrario de {} es "], t_add=['{} más {} son "', "{} más {} es igual a "], t_div=['{} dividido entre {} es "'], t_sub=["{} menos {} es igual a "], t_day=["El día después del {} es el ", "Después del {} viene el "]),
    "it": dict(num="uno due tre quattro cinque sei sette otto nove dieci", day="lunedì martedì mercoledì giovedì venerdì sabato domenica",
               opp="caldo/freddo grande/piccolo su/giù giorno/notte nero/bianco giovane/vecchio veloce/lento ricco/povero bagnato/asciutto pieno/vuoto forte/debole lungo/corto presto/tardi buono/cattivo felice/triste sinistra/destra",
               t_opp=['Il contrario di "{}" è "', "Il contrario di {} è "], t_add=['{} più {} fa "', "{} più {} fa "], t_div=['{} diviso {} fa "'], t_sub=["{} meno {} fa "], t_day=["Il giorno dopo {} è ", "Dopo {} viene "]),
    "pt": dict(num="um dois três quatro cinco seis sete oito nove dez", day="segunda-feira terça-feira quarta-feira quinta-feira sexta-feira sábado domingo",
               opp="quente/frio grande/pequeno cima/baixo dia/noite preto/branco jovem/velho rápido/lento rico/pobre molhado/seco cheio/vazio forte/fraco longo/curto cedo/tarde bom/mau feliz/triste esquerda/direita",
               t_opp=['O contrário de "{}" é "', "O contrário de {} é "], t_add=["{} mais {} são ", '{} mais {} é igual a "'], t_div=["{} dividido por {} é "], t_sub=["{} menos {} é igual a "], t_day=["O dia depois de {} é ", "Depois de {} vem "]),
    "nl": dict(num="een twee drie vier vijf zes zeven acht negen tien", day="maandag dinsdag woensdag donderdag vrijdag zaterdag zondag",
               opp="heet/koud groot/klein boven/beneden dag/nacht zwart/wit jong/oud snel/langzaam rijk/arm nat/droog vol/leeg sterk/zwak lang/kort vroeg/laat goed/slecht blij/verdrietig links/rechts",
               t_opp=['Het tegenovergestelde van "{}" is "', "Het tegenovergestelde van {} is "], t_add=["{} plus {} is ", '{} plus {} is "'], t_div=["{} gedeeld door {} is "], t_sub=["{} min {} is "], t_day=["De dag na {} is ", "Na {} komt "]),
    "sv": dict(num="ett två tre fyra fem sex sju åtta nio tio", day="måndag tisdag onsdag torsdag fredag lördag söndag",
               opp="varm/kall stor/liten upp/ner dag/natt svart/vit ung/gammal snabb/långsam rik/fattig våt/torr full/tom stark/svag lång/kort tidig/sen bra/dålig glad/ledsen vänster/höger",
               t_opp=['Motsatsen till "{}" är "', "Motsatsen till {} är "], t_add=["{} plus {} är ", '{} plus {} blir "'], t_div=["{} delat med {} är "], t_sub=["{} minus {} är "], t_day=["Dagen efter {} är ", "Efter {} kommer "]),
    "pl": dict(num="jeden dwa trzy cztery pięć sześć siedem osiem dziewięć dziesięć", day="poniedziałek wtorek środa czwartek piątek sobota niedziela",
               opp="gorący/zimny duży/mały góra/dół dzień/noc czarny/biały młody/stary szybki/wolny bogaty/biedny mokry/suchy pełny/pusty silny/słaby długi/krótki wcześnie/późno dobry/zły szczęśliwy/smutny lewo/prawo",
               t_opp=['Przeciwieństwo słowa "{}" to "', "Przeciwieństwem słowa {} jest "], t_add=["{} plus {} to ", '{} plus {} równa się "'], t_div=["{} podzielone przez {} to "], t_sub=["{} minus {} to "], t_day=["Dzień po dniu {} to ", "Po dniu {} następuje "]),
    "tr": dict(num="bir iki üç dört beş altı yedi sekiz dokuz on", day="pazartesi salı çarşamba perşembe cuma cumartesi pazar",
               opp="sıcak/soğuk büyük/küçük yukarı/aşağı gündüz/gece siyah/beyaz genç/yaşlı hızlı/yavaş zengin/fakir ıslak/kuru dolu/boş güçlü/zayıf uzun/kısa erken/geç iyi/kötü mutlu/üzgün sol/sağ",
               t_opp=['"{}" kelimesinin zıttı "', "{} kelimesinin zıt anlamlısı "], t_add=["{} artı {} eşittir ", '{} artı {} eder "'], t_div=["{} bölü {} eşittir "], t_sub=["{} eksi {} eşittir "], t_day=["{} gününden sonraki gün ", "{} gününden sonra gelen gün "]),
    "ru": dict(num="один два три четыре пять шесть семь восемь девять десять", day="понедельник вторник среда четверг пятница суббота воскресенье",
               opp="горячий/холодный большой/маленький вверх/вниз день/ночь чёрный/белый молодой/старый быстрый/медленный богатый/бедный мокрый/сухой полный/пустой сильный/слабый длинный/короткий рано/поздно хороший/плохой счастливый/грустный лево/право",
               t_opp=['Противоположность слова "{}" — это "', "Антоним слова {} — это "], t_add=["{} плюс {} равно ", '{} плюс {} будет "'], t_div=["{} разделить на {} равно "], t_sub=["{} минус {} равно "], t_day=["День после дня {} — это ", "После дня {} идёт "]),
    "zh": dict(num="一 二 三 四 五 六 七 八 九 十", day="星期一 星期二 星期三 星期四 星期五 星期六 星期日",
               opp="热/冷 大/小 上/下 白天/夜晚 黑/白 年轻/老 快/慢 富/穷 湿/干 满/空 强/弱 长/短 早/晚 好/坏 快乐/悲伤 左/右",
               t_opp=["“{}”的反义词是“", "{}的反义词是"], t_add=["{}加{}等于", "{}加{}是"], t_div=["{}除以{}等于"], t_sub=["{}减{}等于"], t_day=["{}的后一天是", "{}之后是"]),
    "ja": dict(num="一 二 三 四 五 六 七 八 九 十", day="月曜日 火曜日 水曜日 木曜日 金曜日 土曜日 日曜日",
               opp="熱い/冷たい 大きい/小さい 上/下 昼/夜 黒/白 若い/古い 速い/遅い 裕福/貧乏 濡れた/乾いた 満杯/空 強い/弱い 長い/短い 早い/遅い 良い/悪い 嬉しい/悲しい 左/右",
               t_opp=["「{}」の反対は「", "{}の反対語は"], t_add=["{}足す{}は", "{}たす{}は"], t_div=["{}割る{}は"], t_sub=["{}引く{}は"], t_day=["{}の次の日は", "{}の翌日は"]),
}
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
items, seen = [], set()


def add(text, word, native, kind):
    if text in seen: return
    seen.add(text)
    items.append({"ids": enc(text), "label": 0, "word": word, "aliases": [native], "kind": kind, "text": text})


for lang, d in L.items():
    num, day, opp = d["num"].split(), d["day"].split(), [p.split("/") for p in d["opp"].split()]
    assert len(num) == 10 and len(day) == 7 and len(opp) == 16, lang
    for (a, b), (ea, eb) in zip(opp, OPP_EN):
        for t in d["t_opp"]:
            add(t.format(a), eb, b, f"{lang}/opp"); add(t.format(b), ea, a, f"{lang}/opp")
    for i in range(1, 11):
        for j in range(1, 11):
            if i + j <= 10:
                for t in d["t_add"]: add(t.format(num[i - 1], num[j - 1]), NUM_EN[i + j - 1], num[i + j - 1], f"{lang}/add")
            if i > j:
                for t in d["t_sub"]: add(t.format(num[i - 1], num[j - 1]), NUM_EN[i - j - 1], num[i - j - 1], f"{lang}/sub")
            if i % j == 0 and j > 1 and i > j:
                for t in d["t_div"]: add(t.format(num[i - 1], num[j - 1]), NUM_EN[i // j - 1], num[i // j - 1], f"{lang}/div")
    for k in range(7):
        for t in d["t_day"]: add(t.format(day[k]), DAY_EN[(k + 1) % 7], day[(k + 1) % 7], f"{lang}/day")
rng.shuffle(items)
torch.save(items, sys.argv[1])
print(len(items), "items in", len(L), "languages")
for it in items[:6]: print("  ", repr(it["text"]), "->", it["word"], it["aliases"])
