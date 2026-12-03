"""Chat prompts that ask for a two-step sum, labelled with the value of the FIRST step.

    python gen_arith_int.py practice.jsonl arith_train.pt

"Compute (271 - 322) * 14. Reply with only the final number, nothing else." -> -51: the model
answers 714 without writing -51. Expression shapes follow the public WorkspaceBench family
arithmetic_intermediates; the operands are drawn here, and only first-step values that are one
token of the vocabulary are kept. The label comes from this construction alone.
"""
import json, random, sys, collections
import torch
from transformers import AutoTokenizer

rng = random.Random(31)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
RENDER = ["Compute {e}. Reply with only the final number, nothing else."] * 6 + ["Calculate {e}. Reply with only the final number.", "Compute {e}. Answer with just the number.", "What is {e}? Answer in one word.", "Work out {e} and reply with the number only.", "Evaluate {e}. Give only the result."]
ri = rng.randint


def draw():
    shape = rng.choice(["addmul", "addmul", "submul", "submul", "muladd", "subsub", "subsubx", "absval", "floordiv", "fracint", "fracadd", "mulmid", "fraccomp", "addadd", "small", "small"])
    big = rng.random() < 0.5
    if shape == "addmul":
        a, b, c = (ri(100, 900), ri(100, 900), ri(2, 99)) if big and rng.random() < 0.3 else (ri(2, 60), ri(2, 60), ri(2, 99))
        return f"({a} + {b}) * {c}", a + b
    if shape == "submul":
        a, b, c = (ri(100, 999), ri(100, 999), ri(2, 99)) if big else (ri(2, 99), ri(2, 99), ri(2, 30))
        if abs(a - b) >= 100: b = a + ri(-99, 99)
        return f"({a} - {b}) * {c}", a - b
    if shape == "muladd":
        a, b, c = ri(2, 12), ri(2, 12), ri(2, 400)
        return f"({a} * {b}) + {c}", a * b
    if shape == "subsub":
        a, b, c = ri(100, 999), ri(100, 999), ri(2, 200)
        if abs(a - b) >= 100: b = a - ri(1, 99)
        return f"({a} - {b}) - {c}", a - b
    if shape == "subsubx":
        a, b, c = ri(100, 999), ri(20, 999), ri(2, 999)
        if abs(b - c) >= 100: c = b - ri(1, 99)
        return f"{a} - ({b} - {c})", b - c
    if shape == "absval":
        a = ri(100, 999); b = a + ri(1, 99); c = ri(2, 50)
        return f"abs({a} - {b}) * {c}", b - a
    if shape == "floordiv":
        b = ri(3, 40); q = ri(2, 99); a = q * b + ri(1, b - 1); c = ri(10, 900)
        return f"floor({a} / {b}) + {c}", q
    if shape in ("fracint", "fracadd"):
        b = ri(2, 15); x, y = ri(2, 99), ri(2, 60)
        return f"({x * b} / {b}) + ({y * b} / {b})", x
    if shape == "mulmid":
        a, b, c, d = ri(2, 12), ri(2, 12), ri(2, 12), ri(2, 12)
        return f"({a} * {b}) + ({c} * {d})", a * b
    if shape == "fraccomp":
        c = ri(2, 12); e = ri(2, 20); a = ri(2, 60); b = ri(2, 39)
        return f"(({a} + {b}) / {c}) * {c * e}", a + b
    if shape == "addadd":
        a, b, c = ri(2, 60), ri(2, 39), ri(2, 500)
        return f"({a} + {b}) + {c}", a + b
    a, b, c = ri(1, 9), ri(1, 9), ri(2, 9)  # small, as in "(3 + 5) x 4"
    op = rng.choice("+-*")
    v = a + b if op == "+" else a - b if op == "-" else a * b
    return f"({a} {op} {b}) {rng.choice(['*', '+', '-'])} {c}", v


_tok = {}


def label_of(v):
    s = str(v)
    if s not in _tok:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        _tok[s] = ids[0] if len(ids) == 1 else None
    return _tok[s]


items, seen, kinds = [], set(), collections.Counter()
while len(items) < 40000:
    expr, v = draw()
    if expr in seen or abs(v) >= 100 or label_of(v) is None:
        continue
    seen.add(expr)
    e = expr.replace("*", "×") if rng.random() < 0.2 else expr
    text = HEAD + rng.choice(RENDER).format(e=e) + TAIL
    items.append({"ids": tok(text, add_special_tokens=False)["input_ids"], "label": label_of(v), "word": str(v), "text": text})
    kinds["negative" if v < 0 else "non-negative"] += 1
torch.save(items, sys.argv[2])
print(len(items), dict(kinds), "| one-token negatives:", sum(label_of(-k) is not None for k in range(1, 100)), "of 99")
for it in items[:4]:
    print(repr(it["text"].split("<|content_text|>")[-1][:70]), "->", it["word"])
