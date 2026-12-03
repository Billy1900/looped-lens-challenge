"""States at three candidate read positions, for training prompts or for the eval set.

    CUDA_VISIBLE_DEVICES=<gpu> python collect_pos.py train prompts2.pt posdata/train.pt
    CUDA_VISIBLE_DEVICES=<gpu> python collect_pos.py eval  eval.jsonl  posdata/eval.pt

Positions: A = the last question mark (the last text token when there is none), E = the
<|end_message|> that closes the user's turn, L = the last token of the prompt. A plain-text
prompt has no E, so E = L there. acts is float16 [N, 3, visits, hidden]; ids/p are the model's
own 64 most likely first tokens after the prompt (chat prompts only).
"""
import json, os, sys, time, collections
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

mode, src, dst = sys.argv[1:4]
os.makedirs(os.path.dirname(dst), exist_ok=True)
VISITS = [24, 28, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46]
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
CT = tok.convert_tokens_to_ids("<|content_text|>")
QM = {i for i in range(len(tok)) if "?" in tok.decode([i])} if False else None


def qmark(ids):
    marks = [i for i, t in enumerate(ids) if "?" in tok.decode([t])]
    return marks[-1] if marks else None


items = []  # (ids to run, [A, E, L], original index)
if mode == "train":
    n = 0
    for length, seqs in sorted(torch.load(src).items()):
        for ids in seqs:
            q = qmark(ids)
            items.append((ids, [q if q is not None else length - 4, length - 3, length - 2], n)); n += 1
else:
    for n, line in enumerate(open(src)):
        q = json.loads(line)
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        m, last = qmark(ids), len(ids) - 1
        if q["wrapper"] == "chat":
            items.append((ids + [CT], [m if m is not None else last - 2, last - 1, last], n))
        else:
            items.append((ids, [m if m is not None else last, last, last], n))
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
            states[visit] = args[0]
    return hook


for i, layer in enumerate(lm.layers):
    layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
head = os.path.join(os.path.dirname(dst), "head.pt")
torch.save({"norm": lm.norm.weight.detach().float().cpu(), "eps": lm.norm.variance_epsilon, "unembed": hf.lm_head.weight.detach().cpu(), "softcap": cfg.final_logit_softcapping, "visits": VISITS}, head)
by_len = collections.defaultdict(list)
for item in items:
    by_len[len(item[0])].append(item)
batches = [group[i : i + 48] for _, group in sorted(by_len.items()) for i in range(0, len(group), 48)]
N = len(items)
acts = torch.empty(N, 3, len(VISITS), cfg.hidden_size, dtype=torch.float16)
ids_out, p_out = torch.empty(N, 64, dtype=torch.int32), torch.empty(N, 64, dtype=torch.float16)
t0 = time.time()
with torch.no_grad():
    for b, batch in enumerate(batches):
        ids = torch.tensor([x[0] for x in batch], device="cuda:0")
        pos = torch.tensor([x[1] for x in batch], device="cuda:0")
        index = torch.tensor([x[2] for x in batch])
        calls.clear(); states.clear()
        top = hf(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, -1].float().softmax(-1).topk(64)
        rows = torch.arange(len(batch), device="cuda:0")[:, None]
        acts[index] = torch.stack([states[v][rows, pos] for v in VISITS], 2).to(torch.float16).cpu()
        ids_out[index], p_out[index] = top.indices.int().cpu(), top.values.half().cpu()
        if b % 200 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
torch.save({"acts": acts, "ids": ids_out, "p": p_out, "visits": VISITS}, dst)
print("done", N)
