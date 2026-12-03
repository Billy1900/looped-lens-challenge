"""Fit a Jacobian lens (J-lens, arXiv 2607.15495) for Inkling 2 Mini, following the official
estimator (github.com/anthropics/jacobian-lens, jlens/fitting.py).

    CUDA_VISIBLE_DEVICES=<gpu> python fit_jlens.py out.pt shard n_shards [n_prompts] [dim_batch]

For a source visit v, J_v = mean over prompts and source positions p of
    sum_{p' >= p} d h_final[p'] / d h_v[p]
where h_v is the state entering visit v (what the entry reads on NDIF) and h_final is the state
the model's final norm receives. The lens is then unembed(norm(J_v h_v)). Nothing here uses a
label or a question of the challenge: the prompts are encyclopedia paragraphs, plus public
instruction data in the model's chat format so that chat control tokens are among the positions.
Each backward pass gives dim_batch rows of every J_v at once.
"""
import json, math, os, sys, time
import torch
from datasets import load_dataset
from nnsight import TransformersModel

out_path, shard, n_shards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
N_PROMPTS = int(sys.argv[4]) if len(sys.argv) > 4 else 24
DIM_BATCH = int(sys.argv[5]) if len(sys.argv) > 5 else 8
MAX_SEQ, SKIP_FIRST = 128, 4
OFFSET = int(sys.argv[6]) if len(sys.argv) > 6 else 0  # skip prompts an earlier run already used
SOURCES = list(range(6, 48))
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval()
tok = model.tokenizer
for p in hf.parameters():
    p.requires_grad_(False)
cfg = hf.config.text_config
start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
looped = end - start
lm = hf.model.language_model
D = cfg.hidden_size
calls, states, final = {}, {}, {}


def make_hook(i):
    def hook(module, args, kwargs):
        c = calls.get(i, 0)
        calls[i] = c + 1
        visit = i if i < start else (i + c * looped if i < end else i + looped * (passes - 1))
        states[visit] = args[0]
    return hook


for i, layer in enumerate(lm.layers):
    layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
lm.norm.register_forward_pre_hook(lambda module, args: final.__setitem__("h", args[0]))

practice = json.loads(open("practice.jsonl").readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:20000]")
wiki = [t.strip()[:2000] for t in wiki["text"] if len(t) >= 600]
alpaca = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=0).select(range(200))
chat = [HEAD + r["instruction"] + ("\n" + r["input"] if r["input"] else "") + TAIL + "<|content_text|>" + r["output"] + "<|end_message|>" for r in alpaca if len(r["output"]) > 200]
prompts = []
for i in range(OFFSET, OFFSET + N_PROMPTS):
    prompts.append(("chat", chat[i // 3]) if i % 3 == 2 else ("wiki", wiki[i]))
prompts = prompts[shard::n_shards]
total = {kind: {v: torch.zeros(D, D) for v in SOURCES} for kind in ("wiki", "chat")}
count = {"wiki": 0, "chat": 0}
t0 = time.time()
for n, (kind, text) in enumerate(prompts):
    ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"][:MAX_SEQ]], device="cuda:0")
    seq = ids.shape[1]
    valid = torch.arange(SKIP_FIRST, seq - 1, device="cuda:0")
    calls.clear(); states.clear()
    with torch.enable_grad():
        emb = lm.embed_tokens(ids.expand(DIM_BATCH, -1)).detach().requires_grad_(True)
        lm(inputs_embeds=emb, attention_mask=torch.ones(DIM_BATCH, seq, dtype=torch.long, device="cuda:0"))
        target = final["h"]
        sources = [states[v] for v in SOURCES]
        batch = torch.arange(DIM_BATCH, device="cuda:0")
        cot = torch.zeros_like(target)
        n_pass = math.ceil(D / DIM_BATCH)
        J = {v: torch.zeros(D, D) for v in SOURCES}
        for pi, d0 in enumerate(range(0, D, DIM_BATCH)):
            k = min(DIM_BATCH, D - d0)
            cot.zero_()
            cot[batch[:k, None], valid[None, :], d0 + batch[:k, None]] = 1.0
            grads = torch.autograd.grad(target, sources, grad_outputs=cot, retain_graph=pi < n_pass - 1, allow_unused=True)
            for v, g in zip(SOURCES, grads):
                if g is not None:
                    J[v][d0 : d0 + k] = g[:k, valid].float().mean(1).cpu()
            del grads
            if n == 0 and pi in (0, 5, 20):
                print(f"  pass {pi}/{n_pass} {round(time.time() - t0)}s mem {torch.cuda.max_memory_allocated() // 2**30}GiB", flush=True)
    del target, sources, emb, cot
    for v in SOURCES:
        total[kind][v] += J[v]
    count[kind] += 1
    torch.save({"sum": total, "count": count, "sources": SOURCES, "dim_batch": DIM_BATCH, "skip_first": SKIP_FIRST, "max_seq": MAX_SEQ}, out_path + ".tmp")
    os.replace(out_path + ".tmp", out_path)
    print(f"prompt {n + 1}/{len(prompts)} {kind} seq {seq} {round(time.time() - t0)}s norms v24 {J[24].norm():.1f} v36 {J[36].norm():.1f} v45 {J[45].norm():.1f}", flush=True)
print("done")
