"""Chat translators trained toward the WORD the model answers with, not its first token.

    CUDA_VISIBLE_DEVICES=<gpu> python train_word.py run_dir [epochs] [mix]

The model often starts an answer with a capitalised fragment ("Basket" + "ball"), which is what
a lens trained on its first-token distribution then reads out. Here the target is the one-token
form of the first word the model writes (" basketball"), taken from collect_word.py. Where that
word has no one-token form, or is a function word, the target stays the first-token
distribution. `mix` in [0, 1] is the weight of the first-token distribution kept alongside the
word. States: the last prompt token (position L of collect_pos.py), visits 43-46.
"""
import math, os, re, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

run_dir = sys.argv[1]
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
MIX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
PV = [43, 44, 45, 46]
BATCH, LR = 256, 2e-4
os.makedirs(run_dir, exist_ok=True)
dev = "cuda:0"
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
head = torch.load("posdata/head.pt")
ALLV = head["visits"]; cols = [ALLV.index(v) for v in PV]
U = head["unembed"].float().to(dev); gamma, eps, cap = head["norm"].to(dev), head["eps"], head["softcap"]
STOP = {"the", "a", "an", "it", "i", "in", "there", "this", "that", "to", "of", "he", "she", "they", "we", "you", "answer", "one", "is", "as", "at", "on", "no", "yes", "not", "and", "for", "its", "his", "her"}
_single = {}


def one_token(form):
    if form not in _single:
        ids = tok(form, add_special_tokens=False)["input_ids"]
        _single[form] = ids[0] if len(ids) == 1 else None
    return _single[form]


def word_label(token_ids):
    text = tok.decode(token_ids).strip()
    m = re.match(r"[^\W_]+(?:[-'][^\W_]+)*", text)
    if not m:
        return None
    w = m.group(0)
    if w.lower() in STOP:
        return None
    for form in (" " + w.lower(), " " + w, w.lower(), w):
        t = one_token(form)
        if t is not None:
            return t
    return None


acts, ids, p, label = [], [], [], []
for d in ("posdata3", "posdata4"):
    data = torch.load(f"{d}/train.pt"); words = torch.load(f"{d}/words.pt")
    acts.append(data["acts"][:, 2][:, cols].clone()); ids.append(data["ids"].long()); p.append(data["p"].float())
    label += [word_label(w.tolist()) for w in words]
    del data
acts, ids, p = torch.cat(acts), torch.cat(ids), torch.cat(p)
p = p / p.sum(-1, keepdim=True)
has = torch.tensor([l is not None for l in label]); lab = torch.tensor([l if l is not None else 0 for l in label])
N, V, H = acts.shape
print("examples", N, "with a word target", int(has.sum()), "mix", MIX, flush=True)
for n in range(0, 40000, 4000):
    print("   ", repr(tok.decode(ids[n, :1].tolist())), "->", repr(tok.decode([lab[n].item()])) if has[n] else "(first-token distribution)")
W = torch.nn.Parameter(torch.eye(H, device=dev).repeat(V, 1, 1)); b = torch.nn.Parameter(torch.zeros(V, H, device=dev))
steps = EPOCHS * (N // BATCH)
opt = torch.optim.Adam([W, b], lr=LR)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))


def lens(k, h):
    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    y = x @ W[k].T + b[k]
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return torch.tanh(y @ U.T / cap) * cap


t0 = time.time()
for epoch in range(EPOCHS):
    order = torch.randperm(N); total = 0.0
    for i in range(0, N - BATCH + 1, BATCH):
        idx = order[i : i + BATCH]
        a, ti, tp = acts[idx].to(dev), ids[idx].to(dev), p[idx].to(dev)
        hl, yl = has[idx].to(dev).float(), lab[idx].to(dev)
        opt.zero_grad(set_to_none=True)
        for k in range(V):
            logq = F.log_softmax(lens(k, a[:, k]), -1)
            dist = -(tp * logq.gather(1, ti)).sum(-1)
            word = -logq.gather(1, yl[:, None])[:, 0]
            loss = (hl * ((1 - MIX) * word + MIX * dist) + (1 - hl) * dist).mean()
            loss.backward(); total += loss.item() / V
        opt.step(); sched.step()
    print(f"epoch {epoch + 1} {round(time.time() - t0)}s loss {total / (N // BATCH):.3f}", flush=True)
with torch.no_grad():
    torch.save({"visits": PV, "positions": "L", "W": W.detach().half().cpu()[None], "b": b.detach().half().cpu()[None]}, f"{run_dir}/lens.pt")
    ev = torch.load("posdata/eval.pt")["acts"][:, 2][:, cols]
    out = torch.zeros(ev.shape[0], 3, V, 20, dtype=torch.int32)
    for i in range(0, ev.shape[0], 128):
        chunk = ev[i : i + 128].to(dev)
        for k in range(V):
            out[i : i + 128, 2, k] = lens(k, chunk[:, k]).topk(20).indices.int().cpu()
    torch.save({"visits": PV, "top": out}, f"{run_dir}/evaltop.pt")
print("done")
