"""Raw logit-lens top-10 ids on the practice questions, at two positions and seven visits.

    python parity.py local  practice.jsonl out.json   # weights on this machine's GPUs
    python parity.py remote practice.jsonl out.json   # NDIF

Run it both ways and compare with compare_parity.py: the entry runs on NDIF, so anything trained
on local activations is only useful if the two agree.
"""
import json, sys, time
import torch
import nnsight
from nnsight import TransformersModel
from transformers import AutoTokenizer

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
VISITS = [24, 36, 43, 44, 45, 46, 47]
mode, src, dst = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(MODEL_ID)
if mode == "local":
    n = torch.cuda.device_count()
    # A shared server: take what each visible GPU has free now, less a margin for the forward pass.
    free = {i: torch.cuda.mem_get_info(i)[0] // 2**30 - 6 for i in range(n)}
    print("free GiB budget per GPU:", free, flush=True)
    model = TransformersModel(MODEL_ID, device_map="auto", max_memory={i: f"{g}GiB" for i, g in free.items() if g > 4}, dispatch=True)
else:
    model = TransformersModel(MODEL_ID)
cfg = model.config.text_config
start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes


def address(v):
    looped = end - start
    if v < start:
        return v, 0
    if v < start + looped * passes:
        return start + (v - start) % looped, (v - start) // looped
    return v - looped * (passes - 1), 0


ADDRESSES = [address(v) for v in VISITS]
qs = [json.loads(l) for l in open(src)]
inputs = []
for q in qs:
    ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
    marks = [i for i, t in enumerate(ids) if "?" in tok.decode([t])]
    inputs.append((torch.tensor([ids]), [marks[-1] if marks else len(ids) - 1, len(ids) - 1]))


def one(ids, positions):
    with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
        per = nnsight.save([])
        for layer, run in ADDRESSES:
            for _ in tracer.iter[run]:
                h = model.model.language_model.layers[layer].input[0, positions]
                s = model.lm_head(model.model.language_model.norm(h))
                per.append(s.float().topk(10).indices.cpu())
        final = model.output.logits[0, -1].float().topk(10).indices.cpu().save()
    return per, final


def remote_all():
    with model.session(remote=True):
        best = []
        for ids, positions in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per = []
                for layer, run in ADDRESSES:
                    for _ in tracer.iter[run]:
                        h = model.model.language_model.layers[layer].input[0, positions]
                        s = model.lm_head(model.model.language_model.norm(h))
                        per.append(s.float().topk(10).indices.cpu())
                final = model.output.logits[0, -1].float().topk(10).indices.cpu()
            best.append((per, final))
        nnsight.save(best)
    return best


t0 = time.time()
if mode == "local":
    with torch.no_grad():
        best = [one(ids, positions) for ids, positions in inputs]
else:
    best = remote_all()
print(mode, "took", round(time.time() - t0, 1), "s")
out = {q["id"]: {"visits": {str(v): p.tolist() for v, p in zip(VISITS, per)}, "final": final.tolist()} for q, (per, final) in zip(qs, best)}
json.dump(out, open(dst, "w"))
for q in qs:
    o = out[q["id"]]
    print(q["id"], "| qmark v45:", [tok.decode([t]) for t in o["visits"]["45"][0][:4]], "| last v45:", [tok.decode([t]) for t in o["visits"]["45"][1][:4]], "| next:", [tok.decode([t]) for t in o["final"][:2]])
