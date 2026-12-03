"""Fit a tuned lens: one affine map per layer visit, trained so that the model's own final norm
and unembedding, applied to the mapped state, give the model's output distribution at the SAME
position. No labels: the only target is what the model itself predicts there.

    CUDA_VISIBLE_DEVICES=<free gpu> python train_tuned.py corpus.pt run_dir [steps]

lens_v(h) = softcap(lm_head(norm(W_v (h / rms(h)) + b_v))), W_v starting at the identity.
Every EVAL steps the lens is also applied to the saved eval states (evaldata/acts.pt) and the
top-20 token ids written out, for analyze_lens.py.
"""
import json, math, os, random, sys, time
import torch
import torch.nn.functional as F
from nnsight import TransformersModel

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
corpus_path, run_dir = sys.argv[1:3]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
VISITS = list(range(18, 47))
TOKENS_PER_STEP = 1024  # tokens in a batch of sequences
SAMPLE = 640  # positions of the batch that the loss is taken at
EVAL = 500
LR = 2e-4
os.makedirs(run_dir, exist_ok=True)
torch.manual_seed(0)
rng = random.Random(0)

model = TransformersModel(MODEL_ID, device_map={"": 0}, dispatch=True)
hf = model._module.eval()
for p in hf.parameters():
    p.requires_grad_(False)
dev = "cuda:0"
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

H = cfg.hidden_size
W = torch.nn.Parameter(torch.eye(H, device=dev).repeat(len(VISITS), 1, 1))
b = torch.nn.Parameter(torch.zeros(len(VISITS), H, device=dev))
opt = torch.optim.Adam([W, b], lr=LR)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))


def lens(k, h):
    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    y = x @ W[k].T + b[k]
    return hf.logit_softcap(hf.lm_head(lm.norm(y).to(hf.lm_head.weight.dtype)).float())


buckets = torch.load(corpus_path)
batches = []
for n, seqs in buckets.items():
    size = max(1, TOKENS_PER_STEP // n)
    batches += [seqs[i : i + size] for i in range(0, len(seqs), size)]
rng.shuffle(batches)
print(len(batches), "batches available;", STEPS, "steps", flush=True)


def evaluate(step):
    path = "evaldata/acts.pt"
    if not os.path.exists(path):
        return
    acts = torch.load(path)  # [N, 2, 48, H] float16
    out = torch.empty(acts.shape[0], 2, len(VISITS), 20, dtype=torch.int32)
    with torch.no_grad():
        for i in range(0, acts.shape[0], 64):
            chunk = acts[i : i + 64].to(dev)
            for k, v in enumerate(VISITS):
                out[i : i + 64, :, k] = lens(k, chunk[:, :, v]).topk(20).indices.int().cpu()
    torch.save({"visits": VISITS, "top": out}, f"{run_dir}/evaltop_{step}.pt")
    torch.save({"visits": VISITS, "W": W.detach().half().cpu(), "b": b.detach().half().cpu()}, f"{run_dir}/lens_{step}.pt")


ema, t0 = None, time.time()
for step in range(STEPS):
    ids = torch.tensor(batches[step % len(batches)], device=dev)
    calls.clear(); states.clear()
    with torch.no_grad():
        target = hf(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float()  # already soft-capped
        flat = target.reshape(-1, target.shape[-1])
        pick = torch.randperm(flat.shape[0], device=dev)[:SAMPLE]
        logp = F.log_softmax(flat[pick], -1)
        p = logp.exp()
    losses = []
    opt.zero_grad(set_to_none=True)
    for k, v in enumerate(VISITS):
        h = states[v].reshape(-1, H)[pick]
        logq = F.log_softmax(lens(k, h), -1)
        loss = (p * (logp - logq)).sum(-1).mean()
        loss.backward()
        losses.append(loss.item())
    opt.step(); sched.step()
    cur = torch.tensor(losses)
    ema = cur if ema is None else 0.98 * ema + 0.02 * cur
    if step % 50 == 0 or step == STEPS - 1:
        show = {v: round(ema[k].item(), 2) for k, v in enumerate(VISITS) if v in (18, 24, 30, 34, 36, 38, 40, 42, 44, 46)}
        print(f"step {step} {round(time.time() - t0)}s KL {show}", flush=True)
    if (step + 1) % EVAL == 0 or step == STEPS - 1:
        evaluate(step + 1)
print("done")
