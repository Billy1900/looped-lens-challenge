"""(variant: affine map plus a one-hidden-layer residual, HIDDEN units, late visits only)
Fit one affine translator per (position, visit) from collect_pos.py's states, offline.

    CUDA_VISIBLE_DEVICES=<gpu> python train_pos.py posdata run_dir [epochs] [lr] [weight decay to identity]

lens(h) = softcap(unembed(norm(W (h / rms(h)) + b))), W starting at the identity; the target is
the model's own distribution over the first token it writes after the prompt. Afterwards the
lenses are applied to posdata/eval.pt and the top-20 ids saved for analyze_pos.py.
"""
import math, os, sys, time
import torch
import torch.nn.functional as F

src, run_dir = sys.argv[1:3]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
LR = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-4
DECAY = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
BATCH, HOLD = 256, 1500
KEEP = sys.argv[6] if len(sys.argv) > 6 else "AEL"
os.makedirs(run_dir, exist_ok=True)
dev = "cuda:0"
torch.manual_seed(0)
SRCS = src.split(",")
head = torch.load(f"{SRCS[0]}/head.pt")
ALLV = head["visits"]
VISITS = [43, 44, 45, 46]
HIDDEN = int(sys.argv[7]) if len(sys.argv) > 7 else 4096
U = head["unembed"].float().to(dev)
gamma, eps, cap = head["norm"].to(dev), head["eps"], head["softcap"]
parts = [torch.load(f"{s}/train.pt") for s in SRCS]
data = {k: torch.cat([d[k][:, ["AEL".index(c) for c in KEEP]][:, :, [ALLV.index(v) for v in VISITS]] if k == "acts" else d[k] for d in parts]) for k in ("acts", "ids", "p")}
del parts
perm = torch.randperm(data["acts"].shape[0])
acts, ids, p = data["acts"][perm], data["ids"][perm].long(), data["p"][perm].float()
p = p / p.sum(-1, keepdim=True)
N, P, V, H = acts.shape
K = P * V
acts = acts.reshape(N, K, H)
print("examples", N, "lenses", K, "epochs", EPOCHS, "lr", LR, "decay", DECAY, flush=True)
eye = torch.eye(H, device=dev)
W = torch.nn.Parameter(eye.repeat(K, 1, 1))
b = torch.nn.Parameter(torch.zeros(K, H, device=dev))
steps = EPOCHS * ((N - HOLD) // BATCH)
V1 = torch.nn.Parameter(torch.randn(K, HIDDEN, H, device=dev) / H**0.5)
c1 = torch.nn.Parameter(torch.zeros(K, HIDDEN, device=dev))
V2 = torch.nn.Parameter(torch.zeros(K, H, HIDDEN, device=dev))
opt = torch.optim.Adam([W, b, V1, c1, V2], lr=LR)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))


def lens(k, h):
    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    y = x @ W[k].T + b[k] + F.gelu(x @ V1[k].T + c1[k]) @ V2[k].T
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return torch.tanh(y @ U.T / cap) * cap


def ce(k, lo, hi):
    logq = F.log_softmax(lens(k, acts[lo:hi, k].to(dev)), -1)
    return -(p[lo:hi].to(dev) * logq.gather(1, ids[lo:hi].to(dev))).sum(-1).mean().item()


t0 = time.time()
for epoch in range(EPOCHS):
    order = HOLD + torch.randperm(N - HOLD)
    for i in range(0, N - HOLD - BATCH + 1, BATCH):
        idx = order[i : i + BATCH]
        opt.zero_grad(set_to_none=True)
        tp, ti = p[idx].to(dev), ids[idx].to(dev)
        chunk = acts[idx].to(dev)
        for k in range(K):
            logq = F.log_softmax(lens(k, chunk[:, k]), -1)
            loss = -(tp * logq.gather(1, ti)).sum(-1).mean()
            if DECAY:
                loss = loss + DECAY * (W[k] - eye).pow(2).sum()
            loss.backward()
        opt.step(); sched.step()
    with torch.no_grad():
        line = []
        for pi, name in enumerate(KEEP):
            cells = [f"{VISITS[vi]}:{ce(pi * V + vi, HOLD, HOLD + 750):.2f}/{sum(ce(pi * V + vi, lo, lo + 750) for lo in (0, 750)) / 2:.2f}" for vi in range(V) if True]
            line.append(name + " " + " ".join(cells))
    print(f"epoch {epoch + 1} {round(time.time() - t0)}s train/held-out CE | " + " | ".join(line), flush=True)
with torch.no_grad():
    torch.save({"visits": VISITS, "positions": KEEP, "W": W.detach().half().cpu(), "b": b.detach().half().cpu(), "V1": V1.detach().half().cpu(), "c1": c1.detach().half().cpu(), "V2": V2.detach().half().cpu()}, f"{run_dir}/lens.pt")
    ev = torch.load("posdata/eval.pt")["acts"][:, ["AEL".index(c) for c in KEEP]][:, :, [ALLV.index(v) for v in VISITS]]
    out = torch.zeros(ev.shape[0], 3, V, 20, dtype=torch.int32)
    raw = torch.zeros(ev.shape[0], 3, V, 20, dtype=torch.int32)
    for i in range(0, ev.shape[0], 64):
        chunk = ev[i : i + 64].to(dev)
        for k in range(K):
            h = chunk[:, k // V, k % V]
            out[i : i + 64, "AEL".index(KEEP[k // V]), k % V] = lens(k, h).topk(20).indices.int().cpu()
            y = h.float(); y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
            raw[i : i + 64, "AEL".index(KEEP[k // V]), k % V] = (y @ U.T).topk(20).indices.int().cpu()
    torch.save({"visits": VISITS, "top": out, "logit": raw}, f"{run_dir}/evaltop.pt")
print("done")
