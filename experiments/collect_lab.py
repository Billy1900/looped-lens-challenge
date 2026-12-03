"""States at the last token (or `offset` tokens before it) of labelled plain-text prompts.

    CUDA_VISIBLE_DEVICES=<gpu> python collect_lab.py items.pt out.pt [offset]

items.pt is a list of {"ids", "label", ...}. out.pt holds acts float16 [N, visits 24..46,
hidden], the labels, and for comparison the plain logit lens's top-20 ids at every visit.
"""
import os, sys, time, collections
import torch
from nnsight import TransformersModel

src, dst = sys.argv[1:3]
OFFSET = int(sys.argv[3]) if len(sys.argv) > 3 else 1
os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
VISITS = list(range(24, 47))
items = torch.load(src)
if os.environ.get("SPLIT"):  # no single GPU has room: spread the model over the visible ones
    room = {i: f"{torch.cuda.mem_get_info(i)[0] // 2**30 - 7}GiB" for i in range(torch.cuda.device_count())}
    model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map="auto", max_memory=room, dispatch=True)
else:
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
            states[visit] = args[0][:, -OFFSET].to("cuda:0")
    return hook


for i, layer in enumerate(lm.layers):
    layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
head = os.path.join(os.path.dirname(dst) or ".", "head.pt")
torch.save({"norm": lm.norm.weight.detach().float().cpu(), "eps": lm.norm.variance_epsilon, "unembed": hf.lm_head.weight.detach().cpu(), "softcap": cfg.final_logit_softcapping, "visits": VISITS}, head)
by_len = collections.defaultdict(list)
for n, it in enumerate(items):
    by_len[len(it["ids"])].append((n, it["ids"]))
batches = [group[i : i + 64] for _, group in sorted(by_len.items()) for i in range(0, len(group), 64)]
N = len(items)
acts = torch.empty(N, len(VISITS), cfg.hidden_size, dtype=torch.float16)
logit = torch.empty(N, len(VISITS), 20, dtype=torch.int32)
t0 = time.time()
with torch.no_grad():
    for b, batch in enumerate(batches):
        ids = torch.tensor([x[1] for x in batch], device="cuda:0")
        index = torch.tensor([x[0] for x in batch])
        calls.clear(); states.clear()
        hf(input_ids=ids, attention_mask=torch.ones_like(ids))
        h = torch.stack([states[v] for v in VISITS], 1)
        acts[index] = h.to(torch.float16).cpu()
        head_dev = hf.lm_head.weight.device
        logit[index] = hf.lm_head(lm.norm(h.to(lm.norm.weight.device)).to(head_dev)).float().topk(20).indices.int().cpu()
        if b % 300 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
torch.save({"acts": acts, "label": torch.tensor([it["label"] for it in items]), "logit": logit, "visits": VISITS}, dst)
print("done", N)
