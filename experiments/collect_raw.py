"""States at the last token of plain-text prompts, and the model's own next-token distribution.

    CUDA_VISIBLE_DEVICES=<gpu> python collect_raw.py train raw_prompts.pt rawdata/train.pt
    CUDA_VISIBLE_DEVICES=<gpu> python collect_raw.py eval  eval.jsonl      rawdata/eval.pt

acts is float16 [N, 1, visits 24..46, hidden] for train; for eval it is [N, 3, ...] with the
last token in every slot, so that analyze_pos.py reads it (chat rows are there but not meant).
"""
import json, os, sys, time, collections
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

mode, src, dst = sys.argv[1:4]
os.makedirs(os.path.dirname(dst), exist_ok=True)
VISITS = list(range(24, 47))
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
if mode == "train":
    seqs = [ids for _, group in sorted(torch.load(src).items()) for ids in group]
else:
    seqs = [tok(json.loads(l)["model_input"], add_special_tokens=False)["input_ids"] for l in open(src)]
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval()
cfg = hf.config.text_config
start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
looped = end - start
lm = hf.model.language_model
calls, states = {}, {}


def make_hook(i):
    def hook(module, args, kwargs):
        c = calls.get(i, 0)
        calls[i] = c + 1
        visit = i if i < start else (i + c * looped if i < end else i + looped * (passes - 1))
        if visit in VISITS:
            states[visit] = args[0][:, -1]
    return hook


for i, layer in enumerate(lm.layers):
    layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
torch.save({"norm": lm.norm.weight.detach().float().cpu(), "eps": lm.norm.variance_epsilon, "unembed": hf.lm_head.weight.detach().cpu(), "softcap": cfg.final_logit_softcapping, "visits": VISITS}, os.path.join(os.path.dirname(dst), "head.pt"))
by_len = collections.defaultdict(list)
for n, ids in enumerate(seqs):
    by_len[len(ids)].append((n, ids))
batches = [group[i : i + 64] for _, group in sorted(by_len.items()) for i in range(0, len(group), 64)]
N = len(seqs)
acts = torch.empty(N, len(VISITS), cfg.hidden_size, dtype=torch.float16)
ids_out, p_out = torch.empty(N, 64, dtype=torch.int32), torch.empty(N, 64, dtype=torch.float16)
t0 = time.time()
with torch.no_grad():
    for b, batch in enumerate(batches):
        ids = torch.tensor([x[1] for x in batch], device="cuda:0")
        index = torch.tensor([x[0] for x in batch])
        calls.clear(); states.clear()
        top = hf(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, -1].float().softmax(-1).topk(64)
        acts[index] = torch.stack([states[v] for v in VISITS], 1).to(torch.float16).cpu()
        ids_out[index], p_out[index] = top.indices.int().cpu(), top.values.half().cpu()
        if b % 300 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
acts = acts[:, None] if mode == "train" else acts[:, None].expand(-1, 3, -1, -1).contiguous()
torch.save({"acts": acts, "ids": ids_out, "p": p_out, "visits": VISITS}, dst)
print("done", N)
