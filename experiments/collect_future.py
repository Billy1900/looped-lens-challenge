"""States at the read position, and the model's own next output, for prompts.pt.

    CUDA_VISIBLE_DEVICES=<gpu> python collect_future.py prompts.pt futuredata

acts   float16 [N, visits 18..46, hidden]  the state entering each visit at the model-turn token
ids/p  the 64 most likely tokens, and their probabilities, of what the model writes first
head.pt  the final norm's weight, the unembedding and the soft cap, to train a lens offline
"""
import os, sys, time
import torch
from nnsight import TransformersModel

src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
VISITS = list(range(18, 47))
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
            states[visit] = args[0][:, -2]  # the model-turn token; the last one is <|content_text|>
    return hook


for i, layer in enumerate(lm.layers):
    layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
torch.save({"norm": lm.norm.weight.detach().float().cpu(), "eps": lm.norm.variance_epsilon, "unembed": hf.lm_head.weight.detach().cpu(), "softcap": cfg.final_logit_softcapping, "visits": VISITS}, f"{dst}/head.pt")
buckets = torch.load(src)
batches = [seqs[i : i + 48] for n, seqs in sorted(buckets.items()) for i in range(0, len(seqs), 48)]
acts, ids_out, p_out, t0 = [], [], [], time.time()
with torch.no_grad():
    for n, batch in enumerate(batches):
        ids = torch.tensor(batch, device="cuda:0")
        calls.clear(); states.clear()
        logits = hf(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, -1].float()
        top = logits.softmax(-1).topk(64)
        acts.append(torch.stack([states[v] for v in VISITS], 1).to(torch.float16).cpu())
        ids_out.append(top.indices.int().cpu()); p_out.append(top.values.half().cpu())
        if n % 100 == 0:
            print(n, len(batches), round(time.time() - t0), "s", flush=True)
torch.save({"acts": torch.cat(acts), "ids": torch.cat(ids_out), "p": torch.cat(p_out)}, f"{dst}/train.pt")
print("done", sum(a.shape[0] for a in acts))
