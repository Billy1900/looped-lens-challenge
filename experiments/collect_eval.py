"""Run the local model over eval.jsonl and keep what any position or visit rule could need.

    CUDA_VISIBLE_DEVICES=<free gpu> python collect_eval.py eval.jsonl out_dir

For each question, in one forward pass:
  top    int32 [tokens, 48 visits, 20]   logit-lens top-20 token ids at every position and visit
  acts   float16 [2, 48, 2304]           the states at two positions (last question mark, or the
                                         last text token when there is none; and the last token)
  nxt    int32 [10]                      what the model itself would write next, read after
                                         appending <|content_text|> to a chat prompt
The appended token is only there to see the model's own answer; no state before it is affected.
"""
import json, os, sys, time
import torch
import nnsight
from nnsight import TransformersModel
from transformers import AutoTokenizer

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
free = torch.cuda.mem_get_info(0)[0] // 2**30 - 6
model = TransformersModel(MODEL_ID, device_map={"": 0}, dispatch=True) if free > 58 else TransformersModel(MODEL_ID, device_map="auto", max_memory={i: f"{torch.cuda.mem_get_info(i)[0] // 2**30 - 6}GiB" for i in range(torch.cuda.device_count())}, dispatch=True)
cfg = model.config.text_config
start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
looped = end - start
N_VISITS = cfg.num_hidden_layers + looped * (passes - 1)


def address(v):
    if v < start:
        return v, 0
    if v < start + looped * passes:
        return start + (v - start) % looped, (v - start) // looped
    return v - looped * (passes - 1), 0


ADDRESSES = [address(v) for v in range(N_VISITS)]
CONTENT_TEXT = tok.convert_tokens_to_ids("<|content_text|>")
END = tok.convert_tokens_to_ids("<|end_message|>")
layers = model.model.language_model.layers


def run(ids, positions):
    with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
        tops, acts = nnsight.save([]), nnsight.save([])
        for layer, r in ADDRESSES:
            for _ in tracer.iter[r]:
                h = layers[layer].input[0]
                tops.append(model.lm_head(model.model.language_model.norm(h)).float().topk(20).indices.int().cpu())
                acts.append(h[positions].to(torch.float16).cpu())
        nxt = model.output.logits[0, -1].float().topk(10).indices.int().cpu().save()
    return torch.stack(list(tops), 1), torch.stack(list(acts), 1), nxt


qs = [json.loads(l) for l in open(src)]
meta, t0 = [], time.time()
all_top, all_acts, all_nxt = [], [], []
with torch.no_grad():
    for n, q in enumerate(qs):
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        length = len(ids)
        chat = q["wrapper"] == "chat"
        marks = [i for i, t in enumerate(ids) if "?" in tok.decode([t])]
        last_text = ids.index(END, 8) - 1 if chat and END in ids[8:] else length - 1
        if chat:
            last_text = max(i for i, t in enumerate(ids) if t == END) - 1
        pos_a = marks[-1] if marks else last_text
        run_ids = ids + [CONTENT_TEXT] if chat else ids
        top, acts, nxt = run(torch.tensor([run_ids]), [pos_a, length - 1])
        all_top.append(top[:length].clone())
        all_acts.append(acts)
        all_nxt.append(nxt)
        meta.append({"id": q["id"], "length": length, "qmark": marks[-1] if marks else None, "last_text": last_text, "pos_a": pos_a})
        if n % 200 == 0:
            print(n, len(qs), round(time.time() - t0), "s", q["id"], [tok.decode([t]) for t in nxt[:3].tolist()], flush=True)
torch.save({"meta": meta, "top": all_top, "nxt": torch.stack(all_nxt)}, f"{dst}/tops.pt")
torch.save(torch.stack(all_acts), f"{dst}/acts.pt")
print("done", len(qs), round(time.time() - t0), "s")
