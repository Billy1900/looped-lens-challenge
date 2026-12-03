"""Questions from public datasets, in the model's chat format, to collect states on.

    python make_prompts.py practice.jsonl prompts.pt

None is written for this challenge and none of the eval families is added. Each prompt ends
with the model-turn token (the challenge's read position) followed by <|content_text|>, so that
one forward pass gives both the state at the read position and what the model goes on to say.
"""
import json, random, sys, collections
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

rng = random.Random(0)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
SUFFIX = [" Answer in one word."] * 5 + [" Answer with a single word.", " Give a one-word answer.", " Reply with just the answer.", " Answer briefly.", "", "", ""]
qs = []
nq = load_dataset("google-research-datasets/nq_open", split="train").shuffle(seed=0).select(range(22000))
qs += [("nq", q[0].upper() + q[1:] + "?") for q in nq["question"]]
squad = load_dataset("rajpurkar/squad", split="train").shuffle(seed=1).select(range(10000))
qs += [("squad", q.strip()) for q in squad["question"]]
alpaca = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=1)
qs += [("alpaca", r["instruction"]) for r in alpaca if not r["input"]][:8000]
gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=1).select(range(2000))
qs += [("gsm8k", q) for q in gsm["question"]]
rng.shuffle(qs)
buckets, count = collections.defaultdict(list), collections.Counter()
for source, q in qs:
    ids = tok(HEAD + q + rng.choice(SUFFIX) + TAIL + "<|content_text|>", add_special_tokens=False)["input_ids"]
    if len(ids) > 120:
        continue
    buckets[len(ids)].append(ids)
    count[source] += 1
torch.save(dict(buckets), sys.argv[2])
print(dict(count), sum(count.values()))
