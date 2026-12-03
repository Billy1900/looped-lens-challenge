"""Fit a translator per visit, offline, from the states saved by collect_future.py.

    CUDA_VISIBLE_DEVICES=<gpu> python train_future.py futuredata run_dir [epochs] [rank]

lens_v(h) = softcap(unembed(norm(W_v (h / rms(h)) + b_v))), W_v starting at the identity. The
target is the model's own distribution over the first token it writes after the read position.
No labels and no eval-family prompts are used. With `rank` > 0, W_v = I + U V^T of that rank.
"""
import math, os, sys, time
import torch
import torch.nn.functional as F

src, run_dir = sys.argv[1:3]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
RANK = int(sys.argv[4]) if len(sys.argv) > 4 else 0
BATCH, LR, HOLD = 256, 2e-4, 1500
os.makedirs(run_dir, exist_ok=True)
dev = "cuda:0"
torch.manual_seed(0)
head = torch.load(f"{src}/head.pt")
VISITS = head["visits"]
U = head["unembed"].float().to(dev)
gamma, eps, cap = head["norm"].to(dev), head["eps"], head["softcap"]
data = torch.load(f"{src}/train.pt")
perm = torch.randperm(data["acts"].shape[0])
acts, ids, p = data["acts"][perm], data["ids"][perm].long(), data["p"][perm].float()
p = p / p.sum(-1, keepdim=True)
N, V, H = acts.shape
print("examples", N, "visits", V, "rank", RANK, flush=True)
if RANK:
    A = torch.nn.Parameter(torch.randn(V, H, RANK, device=dev) * 0.01)
    B = torch.nn.Parameter(torch.zeros(V, H, RANK, device=dev))
    params = [A, B]
else:
    W = torch.nn.Parameter(torch.eye(H, device=dev).repeat(V, 1, 1))
    params = [W]
b = torch.nn.Parameter(torch.zeros(V, H, device=dev))
params.append(b)
steps = EPOCHS * ((N - HOLD) // BATCH)
opt = torch.optim.Adam(params, lr=LR if not RANK else 1e-3)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))


def weight(k):
    return W[k] if not RANK else torch.eye(H, device=dev) + B[k] @ A[k].T


def lens(k, h):
    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    y = x @ weight(k).T + b[k]
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return torch.tanh(y @ U.T / cap) * cap


def loss_of(k, lo, hi):
    logq = F.log_softmax(lens(k, acts[lo:hi, k].to(dev)), -1)
    return -(p[lo:hi].to(dev) * logq.gather(1, ids[lo:hi].to(dev))).sum(-1).mean()


def save(tag):
    with torch.no_grad():
        Wf = torch.stack([weight(k) for k in range(V)])
        torch.save({"visits": VISITS, "W": Wf.half().cpu(), "b": b.detach().half().cpu()}, f"{run_dir}/lens_{tag}.pt")
        if os.path.exists("evaldata/acts.pt"):
            ev = torch.load("evaldata/acts.pt")
            out = torch.empty(ev.shape[0], 2, V, 20, dtype=torch.int32)
            for i in range(0, ev.shape[0], 64):
                chunk = ev[i : i + 64].to(dev)
                for k, v in enumerate(VISITS):
                    out[i : i + 64, :, k] = lens(k, chunk[:, :, v]).topk(20).indices.int().cpu()
            torch.save({"visits": VISITS, "top": out}, f"{run_dir}/evaltop_{tag}.pt")


step, t0 = 0, time.time()
for epoch in range(EPOCHS):
    order = HOLD + torch.randperm(N - HOLD)
    for i in range(0, N - HOLD - BATCH + 1, BATCH):
        idx = order[i : i + BATCH]
        opt.zero_grad(set_to_none=True)
        tp, ti = p[idx].to(dev), ids[idx].to(dev)
        for k in range(V):
            logq = F.log_softmax(lens(k, acts[idx, k].to(dev)), -1)
            (-(tp * logq.gather(1, ti)).sum(-1).mean()).backward()
        opt.step(); sched.step(); step += 1
    with torch.no_grad():
        val = [sum(loss_of(k, lo, min(lo + 500, HOLD)).item() for lo in range(0, HOLD, 500)) / 3 for k in range(V)]
        trn = [loss_of(k, HOLD, HOLD + 500).item() for k in range(V)]
    show = {v: f"{trn[k]:.2f}/{val[k]:.2f}" for k, v in enumerate(VISITS) if v in (24, 30, 34, 36, 38, 40, 42, 44, 46)}
    print(f"epoch {epoch + 1} {round(time.time() - t0)}s train/held-out CE {show}", flush=True)
save("final")
print("done")
