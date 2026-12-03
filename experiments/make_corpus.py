"""Generic text to fit a tuned lens on: none of it is written for this challenge.

    python make_corpus.py practice.jsonl corpus.pt

Encyclopedia paragraphs as plain text, and public instruction and question datasets in the
model's chat format, with the dataset's own reply teacher-forced. Sequences are cut to a
multiple of 8 tokens so that equal lengths can share a batch without padding.
"""
import json, random, sys, collections
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

rng = random.Random(0)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])


def chat(user, reply):
    return HEAD + user + TAIL + "<|content_text|>" + reply + "<|end_message|>"


texts = []
wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:60000]")
paragraphs = [t.strip() for t in wiki["text"] if len(t) > 400]
texts += [("wiki", t) for t in rng.sample(paragraphs, 6000)]
alpaca = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=0).select(range(6000))
for r in alpaca:
    user = r["instruction"] + ("\n" + r["input"] if r["input"] else "")
    texts.append(("alpaca", chat(user, r["output"])))
squad = load_dataset("rajpurkar/squad", split="train").shuffle(seed=0).select(range(9000))
SUFFIX = ["", "", " Answer in one word.", " Answer briefly.", " Give a short answer."]
for n, r in enumerate(squad):
    answer = r["answers"]["text"][0]
    if n < 6500:
        texts.append(("squad_chat", chat(r["question"] + rng.choice(SUFFIX), answer)))
    else:
        texts.append(("squad_raw", rng.choice(["Question: {q}\nAnswer: {a}", "Q: {q}\nA: {a}", "{q} {a}"]).format(q=r["question"], a=answer)))
gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0).select(range(2000))
for r in gsm:
    texts.append(("gsm8k", chat(r["question"], r["answer"].replace("####", "The answer is"))))

rng.shuffle(texts)
buckets, count = collections.defaultdict(list), collections.Counter()
for source, text in texts:
    ids = tok(text, add_special_tokens=False)["input_ids"][:128]
    n = len(ids) // 8 * 8
    if n < 16:
        continue
    buckets[n].append(ids[:n])
    count[source] += n
torch.save(dict(buckets), sys.argv[2])
print("tokens by source:", dict(count), "| sequences:", sum(len(b) for b in buckets.values()))
