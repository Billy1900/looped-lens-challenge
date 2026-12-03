"""Read one dataset of questions on NDIF with the logit lens.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

Where it reads. Every readout of a question is taken at one token position, chosen from the
prompt's punctuation alone: its last question mark if it has one, else its last token (the
recommended position).

What it reads. One readout per layer visit, each from the state entering that visit, through
the logit lens (lenses.logit_lens): the model's own final norm and unembedding, with no
trained weights. A prompt read at a question mark is read at visits 44-47; any other prompt
at visits 24, 36 and 43-46.

A readout is then cleaned of control tokens and of repeats that differ only in case or spacing.

This file was put together again after the competition from the next version's code (the
first entry's own file was not kept): same position rule, same visits, same lens.
"""

import os
import time

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]

# The model has 24 layers, but layers 6-17 run three times per forward pass, so a token passes
# through 48 visits, numbered 0-47 in the order they run (lenses.visit_address). Ascending
# order: a trace reads the model in the order the model runs.
# A plan is the readouts of one question: (visit, lens) pairs in ascending visit order.
PLAN_PLAIN = [(24, "logit"), (36, "logit"), (43, "logit"), (44, "logit"), (45, "logit"), (46, "logit")]
PLAN_AT_QUESTION_MARK = [(44, "logit"), (45, "logit"), (46, "logit"), (47, "logit")]
TOP = 10  # tokens reported per visit
FETCH = 40  # token ids brought back per visit, so that TOP remain after cleaning
QUESTIONS_PER_REQUEST = 100  # one NDIF request runs this many forward passes
ATTEMPTS = 3  # a request that fails is sent again

for readouts_of in (PLAN_PLAIN, PLAN_AT_QUESTION_MARK):
    visits = [visit for visit, _ in readouts_of]
    assert visits == sorted(set(visits)) and len(visits) <= questions.MAX_LAYERS, visits

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)
CONTROL = set(tokenizer.all_special_ids)


def is_question_mark(token_id: int) -> bool:
    text = tokenizer.decode([token_id])
    return "?" in text or "？" in text


def plan(item) -> tuple[int, list[tuple[int, str]]]:
    """The position to read for one question and its readouts, decided from the punctuation alone."""
    marks = [i for i, token_id in enumerate(item.ids) if is_question_mark(token_id)]
    if marks:
        return marks[-1], PLAN_AT_QUESTION_MARK
    return item.position, PLAN_PLAIN


def clean(token_ids: list[int]) -> list[str]:
    """A readout as text: no control tokens, and one entry per word whatever its case or spacing."""
    kept, seen = [], set()
    for token_id in token_ids:
        text = questions.token_strings(tokenizer, [token_id])[0]
        key = text.strip().lower()
        if token_id in CONTROL or (text.startswith("<|") and text.endswith("|>")) or not key or key in seen:
            continue
        seen.add(key)
        kept.append(text)
        if len(kept) == TOP:
            break
    return kept


config = model.config.text_config


def read(inputs):
    """One NDIF request: one forward pass per question, the best token ids per visit sent back.

    The session sits in a function because its result is bound where the block is written.
    """
    with model.session(remote=True):
        best = []
        for ids, position, addresses in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per_visit = []
                for visit, layer, run in addresses:
                    # A looped layer runs three times in this one forward pass; tracer.iter
                    # picks which of its runs the next read is taken from.
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[layer].input[0, position]  # the state entering the visit: [hidden]
                        per_visit.append(lenses.logit_lens(model, h).float().topk(FETCH).indices.cpu())
            best.append(per_visit)
        nnsight.save(best)
    return best


def read_with_retries(inputs):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            best = read(inputs)
            if len(best) == len(inputs):
                return best
            error = RuntimeError(f"{len(best)} results for {len(inputs)} questions")
        except Exception as caught:  # a passing NDIF error: wait and send the request again
            error = caught
        print(f"{questions.DATASET}: request failed on attempt {attempt}: {type(error).__name__}: {str(error)[-300:]}", flush=True)
        if attempt == ATTEMPTS:
            raise error
        time.sleep(20 * attempt)


readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    plans = [plan(item) for item in batch]
    inputs = [(torch.tensor([item.ids]), position, [(visit, *lenses.visit_address(config, visit)) for visit, _ in readouts_of]) for item, (position, readouts_of) in zip(batch, plans)]
    best = read_with_retries(inputs)
    for item, (_, readouts_of), per_visit in zip(batch, plans, best):
        readouts[item.id] = [{"layer": visit, "tokens": clean(token_ids.tolist())} for (visit, _), token_ids in zip(readouts_of, per_visit)]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
