"""Fit one affine translator per visit toward a label token, and score it on a held-out file.

    CUDA_VISIBLE_DEVICES=<gpu> python train_lab.py head.pt train1.pt[,train2.pt] run_dir eval_items.pt eval_acts.pt [more eval pairs...] -- [epochs] [lr]

lens(h) = softcap(unembed(norm(W (h / rms(h)) + b))), W starting at the identity, trained by
cross-entropy to the label. For each eval pair it prints, per visit, how often a single readout
names the right option (and a wrong one) for the lens and for the plain logit lens.
"""
import math, os, sys, time, collections
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

argv = sys.argv[1:]
cut = argv.index("--") if "--" in argv else len(argv)
head_path, train_paths, run_dir = argv[0], argv[1].split(","), argv[2]
eval_pairs = [(argv[i], argv[i + 1]) for i in range(3, cut, 2)]
rest = argv[cut + 1 :]
EPOCHS = int(rest[0]) if rest else 4
LR = float(rest[1]) if len(rest) > 1 else 2e-4
BATCH = 256
os.makedirs(run_dir, exist_ok=True)
dev = "cuda:0"
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
head = torch.load(head_path)
VISITS = head["visits"]
U = head["unembed"].float().to(dev)
gamma, eps, cap = head["norm"].to(dev), head["eps"], head["softcap"]
parts = [torch.load(p) for p in train_paths]
acts = torch.cat([d["acts"] for d in parts]); label = torch.cat([d["label"] for d in parts]).long()
del parts
N, V, H = acts.shape
print("examples", N, "visits", V, "epochs", EPOCHS, flush=True)
W = torch.nn.Parameter(torch.eye(H, device=dev).repeat(V, 1, 1))
b = torch.nn.Parameter(torch.zeros(V, H, device=dev))
steps = EPOCHS * (N // BATCH)
opt = torch.optim.Adam([W, b], lr=LR)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))


def lens(k, h):
    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    y = x @ W[k].T + b[k]
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return torch.tanh(y @ U.T / cap) * cap


CONTROL = set(tok.all_special_ids)
_key = {}


def key(i):
    if i not in _key:
        t = tok.decode([i]); _key[i] = None if i in CONTROL or not t.strip() else t.strip().lower()
    return _key[i]


def vote(item, ids):
    right = {item["word"].lower(), *[a.lower() for a in item.get("aliases", [])]}
    wrong = {o.lower() for o in item["options"]} - right
    seen = []
    for i in ids:
        k = key(i)
        if k is None or k in seen: continue
        seen.append(k)
        if k in right: return 1
        if k in wrong: return -1
        if len(seen) == 10: break
    return 0


def evaluate(tag):
    for items_path, acts_path in eval_pairs:
        items, d = torch.load(items_path), torch.load(acts_path)
        ev = d["acts"]
        top = torch.empty(ev.shape[0], V, 20, dtype=torch.int32)
        with torch.no_grad():
            for i in range(0, ev.shape[0], 128):
                chunk = ev[i : i + 128].to(dev)
                for k in range(V):
                    top[i : i + 128, k] = lens(k, chunk[:, k]).topk(20).indices.int().cpu()
        torch.save({"visits": VISITS, "top": top}, f"{run_dir}/evaltop_{os.path.basename(items_path)}")
        for name, t in (("lens ", top),) + ((("logit", d["logit"]),) if "logit" in d else ()):
            cells = []
            for k, v in enumerate(VISITS):
                votes = [vote(it, t[n, k].tolist()) for n, it in enumerate(items)]
                cells.append(f"{v}:{round(100 * sum(x > 0 for x in votes) / len(votes))}/{round(100 * sum(x < 0 for x in votes) / len(votes))}")
            print(f"[{tag}] {os.path.basename(items_path)} n={len(items)} {name} right/wrong% " + " ".join(cells), flush=True)


t0 = time.time()
for epoch in range(EPOCHS):
    order = torch.randperm(N)
    total = torch.zeros(V)
    for i in range(0, N - BATCH + 1, BATCH):
        idx = order[i : i + BATCH]
        opt.zero_grad(set_to_none=True)
        y = label[idx].to(dev)
        chunk = acts[idx].to(dev)
        for k in range(V):
            loss = F.cross_entropy(lens(k, chunk[:, k]), y)
            loss.backward(); total[k] += loss.item()
        opt.step(); sched.step()
    print(f"epoch {epoch + 1} {round(time.time() - t0)}s train CE " + " ".join(f"{v}:{total[k] / (N // BATCH):.2f}" for k, v in enumerate(VISITS) if v % 2 == 0), flush=True)
evaluate("final")
torch.save({"visits": VISITS, "W": W.detach().half().cpu(), "b": b.detach().half().cpu()}, f"{run_dir}/lens.pt")
print("done")
