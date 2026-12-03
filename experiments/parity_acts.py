"""The hidden states themselves, local against NDIF: visits 12, 36 and 45 at the last token."""
import json, sys
import torch
import nnsight
from nnsight import TransformersModel
from transformers import AutoTokenizer

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
ADDRESSES = [(12, 0), (12, 2), (21, 0)]  # visits 12, 36, 45 as (layer, run)
mode, src, dst = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = TransformersModel(MODEL_ID, device_map="auto", dispatch=True) if mode == "local" else TransformersModel(MODEL_ID)
inputs = [torch.tensor([tok(json.loads(l)["model_input"], add_special_tokens=False)["input_ids"]]) for l in open(src)]


def run(remote):
    with model.session(remote=remote):
        acts = []
        for ids in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per = []
                for layer, r in ADDRESSES:
                    for _ in tracer.iter[r]:
                        per.append(model.model.language_model.layers[layer].input[0, -1].detach().float().cpu())
            acts.append(torch.stack(per))
        acts = torch.stack(acts).save()
    return acts


with torch.no_grad():
    acts = run(mode != "local")
torch.save(acts, dst)
print(acts.shape, acts.norm(dim=-1).mean(0))
