"""Read one dataset of questions on NDIF with run-on readouts.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

Where it reads. Every readout of a question is taken at one token position, the question's own
read position (its last token), for every prompt alike.

What it reads. One readout per layer visit in VISITS: four in the loop's second pass and six in its third. For a visit,
the state leaving it at the read position is changed by a low-rank affine map fitted for that
visit (lenses.run_on_edit), put back in place of the model's own, and the model's remaining
layers run on from it: the rest of the loop, the six layers after the loop, the final norm
and the unembedding. The readout is the model's final distribution at the read position. Every
other position, and everything before the visit, is the model's own. With the map at zero the
readout is the model's own next token.

This is a run-on (restart) readout, the trained form of a coda lens. It shows what the model's
later layers name when steered at that visit by one trained change of one state; it does not
by itself show that the state at the visit already holds that word. The maps are the same for
every prompt: nothing is chosen from the prompt's text.

The maps were fitted with the model frozen, by backpropagation through its remaining layers,
on prompts written for the purpose, toward the word each prompt's computation turns on: the
model's own answer, or an intermediate it works out and does not write. None of the training
prompts is a scored question.

One forward pass per question: the prompt is repeated once per visit as rows of one batch, and
each row is changed at its own visit, so the rows never interact.

A readout is then cleaned of control tokens and of repeats that differ only in case or spacing.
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
# through 48 visits, numbered 0-47 in the order they run (lenses.visit_address). Visits 30-41 are
# the third pass and visits 18-29 the second. Ascending order: a trace follows the order the model runs in.
VISITS = [26, 27, 28, 29, 34, 36, 37, 38, 39, 40]
WEIGHTS = ("HenryLa/inkling2-mini-lens", "runon_v5.safetensors")  # A<visit>, B<visit>, b<visit>
TOP = 10  # tokens reported per visit
FETCH = 40  # token ids brought back per visit, so that TOP remain after cleaning
QUESTIONS_PER_REQUEST = 50  # one NDIF request runs this many forward passes, each of len(VISITS) rows
ATTEMPTS = 3  # a request that fails is sent again

assert VISITS == sorted(set(VISITS)) and len(VISITS) <= questions.MAX_LAYERS, VISITS

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)
CONTROL = set(tokenizer.all_special_ids)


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
ADDRESSES = [(visit, *lenses.visit_address(config, visit)) for visit in VISITS]


def read(inputs):
    """One NDIF request: one forward pass per question, the best token ids per visit sent back.

    The session sits in a function because its result is bound where the block is written.
    """
    with model.session(remote=True):
        weights = lenses.fetch(*WEIGHTS)  # once per request, before the first trace
        best = []
        for ids, position in inputs:
            rows = ids.repeat(len(ADDRESSES), 1)  # row r is changed at ADDRESSES[r] and nowhere else
            with model.trace({"input_ids": rows, "attention_mask": torch.ones_like(rows)}) as tracer:
                for row, (visit, layer, run) in enumerate(ADDRESSES):
                    # A looped layer runs three times in this one forward pass; tracer.iter
                    # picks which of its runs is changed.
                    for _ in tracer.iter[run]:
                        out = lenses.layers(model)[layer].output  # the states leaving the visit: [rows, tokens, hidden]
                        out[row, position] = lenses.run_on_edit(out[row, position], weights[f"A{visit}"], weights[f"B{visit}"], weights[f"b{visit}"])
                per_visit = model.output.logits[:, position].float().topk(FETCH).indices.cpu()  # [rows, FETCH]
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
    best = read_with_retries([(torch.tensor([item.ids]), item.position) for item in batch])
    for item, per_visit in zip(batch, best):
        readouts[item.id] = [{"layer": visit, "tokens": clean(token_ids)} for visit, token_ids in zip(VISITS, per_visit.tolist())]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
