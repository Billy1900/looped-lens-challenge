"""Families for train_runon.py from prompts collected earlier.  python prep_runon.py
chatq_train.pt / chatq_eval.pt: one-word chat questions, read where the model's turn opens,
labelled with the word the model itself answers (collect_word.py), kept only when the reply is
that one word and it is not a function word. self_raw.pt: plain sentences to complete, with no
label: the trainer uses the model's own next token as the target."""
import hashlib, random, re, torch
from transformers import AutoTokenizer
rng = random.Random(5)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
STOP = {"the", "a", "an", "it", "i", "in", "there", "this", "that", "to", "of", "he", "she", "they", "we", "you", "answer", "one", "is", "as", "at", "on", "no", "yes", "not", "and", "for", "its", "his", "her"}
exclude = {w.strip() for w in open("bank_words.txt")}
OPEN = tok("<|content_text|>", add_special_tokens=False)["input_ids"]
assert len(OPEN) == 1
train, evals = [], []
for d in ("3", "4"):
    seqs = [ids for _, group in sorted(torch.load(f"prompts{d}.pt").items()) for ids in group]
    words = torch.load(f"posdata{d}/words.pt")
    assert len(seqs) == len(words)
    for ids, w in zip(seqs, words.tolist()):
        text = tok.decode(w)
        m = re.match(r"\s*([^\W_]+(?:[-'][^\W_]+)*)\s*[.!]?\s*<\|end_message\|>", text)
        if not m or ids[-1] != OPEN[0] or m.group(1).lower() in STOP:
            continue
        word = m.group(1)
        item = {"ids": ids[:-1], "label": 0, "word": word, "text": tok.decode(ids[-24:-1])}
        held = int(hashlib.md5(word.lower().encode()).hexdigest(), 16) % 15 == 0
        if word.lower() in exclude: continue
        (evals if held else train).append(item)
rng.shuffle(train); rng.shuffle(evals)
held_words = sorted({e["word"] for e in evals}); evals = evals[:800]
for e in evals:
    same = [w for w in held_words if w != e["word"] and w.isdigit() == e["word"].isdigit()]
    e["options"] = rng.sample(same, 4) + [e["word"]]
torch.save(train, "chatq_train.pt"); torch.save(evals, "chatq_eval.pt")
print("chatq", len(train), len(evals), [(t["text"][-60:], t["word"]) for t in train[:4]])
raw = [ids for _, group in sorted(torch.load("raw_prompts.pt").items()) for ids in group if 4 <= len(ids) <= 60]
rng.shuffle(raw)
torch.save([{"ids": ids, "label": 0, "word": "", "text": ""} for ids in raw[:40000]], "self_raw.pt")
print("self_raw", min(len(raw), 40000), repr(tok.decode(raw[0])))
