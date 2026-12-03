"""Two families of sums whose label is the value after the FIRST step, which is never written.

    python gen_steps.py practice.jsonl arithp_train.pt arithp_eval.pt chain_train.pt chain_eval.pt

arithp: a two-step expression as plain text, in several wordings ("(3 + 5) × 4 = "), read at
its last token. chain: a chat turn that gives a starting number and a list of steps to apply
in order, read where the model's turn opens. Only values that are one token are kept. Eval
items use (first operation, operands) combinations never used for training.
"""
import hashlib, json, random, sys, collections
import torch
from transformers import AutoTokenizer

rng = random.Random(61)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
ri = rng.randint
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]


def one(v):
    return len(enc(str(v))) == 1


def held(key):
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 12 == 0


def first_step():
    op = rng.choice("++--**/")
    if op == "+": a, b = (ri(1, 9), ri(1, 9)) if rng.random() < 0.3 else (ri(2, 60), ri(2, 39)); v = a + b
    elif op == "-": a = ri(3, 99); b = ri(1, a - 1); v = a - b
    elif op == "*": a, b = ri(2, 12), ri(2, 9); v = a * b
    else: b = ri(2, 12); v = ri(2, 20); a = b * v
    return a, op, b, v


PLAIN = ["({a} {op} {b}) {op2} {c} = ", "({a} {op} {b}) {op2} {c} =", "({a} {op} {b}) {op2} {c} equals ", "The value of ({a} {op} {b}) {op2} {c} is ", "Q: What is ({a} {op} {b}) {op2} {c}?\nA: ", "Compute ({a} {op} {b}) {op2} {c}. Answer: ", "{c} {op2} ({a} {op} {b}) = ", "Calculate: ({a} {op} {b}) {op2} {c}\nResult: ", "Fact: ({a} {op} {b}) {op2} {c} is equal to "]
WORDS = {"+": ["the sum of {a} and {b}", "{a} plus {b}"], "-": ["the difference between {a} and {b}", "{a} minus {b}"], "*": ["the product of {a} and {b}", "{a} times {b}"], "/": ["{a} divided by {b}"]}
WORDY = ["Take {w}, then multiply it by {c}. The result is ", "{W}, multiplied by {c}, is ", "If you add {c} to {w}, you get ", "{W}, plus {c}, equals ", "Fact: {w} minus {c} is ", "Double {w} and you get ", "Half of {w} is ", "The square of {w} is "]
arith = {False: [], True: []}; seen = set()
while len(arith[False]) < 40000:
    a, op, b, v = first_step()
    c = ri(2, 12)
    if rng.random() < 0.6:
        op2 = rng.choice("+-*")
        shown = lambda o: {"*": rng.choice(["*", "×", "x"]), "/": rng.choice(["/", "÷"])}.get(o, o)
        text = rng.choice(PLAIN).format(a=a, b=b, c=c, op=shown(op), op2=shown(op2))
    else:
        w = rng.choice(WORDS[op]).format(a=a, b=b)
        text = rng.choice(WORDY).format(w=w, W=w[0].upper() + w[1:], c=c)
    if text in seen or not one(v): continue
    seen.add(text)
    arith[held(f"{a}{op}{b}")].append({"ids": enc(text), "label": 0, "word": str(v), "text": text})

STEP = {"+": ["Add {n}.", "Add {n} to it.", "Increase it by {n}."], "-": ["Subtract {n}.", "Take away {n}.", "Decrease it by {n}."], "*": ["Multiply by {n}.", "Multiply it by {n}.", "Double it."], "/": ["Divide by {n}.", "Halve it."]}
FRAME = [
    "Apply the steps below, in order, to the starting number given at the end.\n{steps}\nThe starting number is {s}. What is the final number? Reply with only the final number, nothing else.",
    "Start with the number {s} and apply the steps below, in order.\n{steps}\nWhat is the final number? Reply with only the final number, nothing else.",
    "Begin with {s}. {inline} What number do you end up with? Answer with just the number.",
    "Take the number {s}. {inline} Reply with only the result.",
    "I am thinking of the number {s}. {inline} What is the final number? Answer in one word.",
]
chain = {False: [], True: []}; seen = set()
while len(chain[False]) < 30000:
    s = ri(2, 60); cur = s; steps = []; first = None
    for k in range(rng.choice([2, 2, 3, 3, 4])):
        op = rng.choice("++--*/")
        if op == "+": n = ri(1, 30); nxt = cur + n
        elif op == "-": n = ri(1, 30); nxt = cur - n
        elif op == "*": n = ri(2, 5); nxt = cur * n
        else:
            ds = [d for d in (2, 3, 4, 5) if cur % d == 0]
            if not ds: op, n, nxt = "+", ri(1, 30), None
            else: n = rng.choice(ds); nxt = cur // n
            if nxt is None: nxt = cur + n
        form = rng.choice(STEP[op])
        if "Double" in form: n, nxt = 2, cur * 2
        if "Halve" in form:
            if cur % 2: form = "Add {n}."; n = ri(1, 30); nxt = cur + n
            else: n, nxt = 2, cur // 2
        steps.append(form.format(n=n)); cur = nxt
        if k == 0: first = cur; key = f"{s}{op}{n}"
    if not (0 <= first < 1000) or not one(first) or first == s: continue
    text = HEAD + rng.choice(FRAME).format(s=s, steps="\n".join(steps), inline=" ".join(steps)) + TAIL
    if text in seen: continue
    seen.add(text)
    chain[held(key)].append({"ids": enc(text), "label": 0, "word": str(first), "text": text})

for name, d, tr, ev in (("arithp", arith, 2, 3), ("chain", chain, 4, 5)):
    evals = d[True][:600]
    for e in evals:
        v = int(e["word"]); opts = set()
        while len(opts) < 4:
            o = v + rng.choice([-10, -5, -3, -2, -1, 1, 2, 3, 5, 10, 11, 20])
            if o != v and o >= 0 and one(o): opts.add(str(o))
        e["options"] = sorted(opts) + [e["word"]]
    torch.save(d[False], sys.argv[tr]); torch.save(evals, sys.argv[ev])
    print(name, len(d[False]), "train,", len(evals), "eval")
    for e in evals[:4]: print("  ", repr(e["text"][-150:]), "->", e["word"], e["options"])
