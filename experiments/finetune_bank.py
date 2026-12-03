"""Continue training the plain-text translators on the public WorkspaceBench banks, with
cross-validation, then fit a final lens on all of them.

    CUDA_VISIBLE_DEVICES=<gpu> python finetune_bank.py out_lens.pt fam1 fam2 ...

Start: runU/lens.pt (fitted on prompts written for this project). Each step mixes a batch of
that original data with bank items, so the lens keeps what it had. Five folds: a fold's items
are never trained on when it is scored. The score is the leaderboard's rule (one vote per
readout, the right option must have more votes than any other) under exact matching.
Plans: T = translator, L = logit lens, E = their mean probability, by visit.
"""
import sys, math, collections
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

out_path, fams = sys.argv[1], sys.argv[2:]
dev = "cuda:0"
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
head = torch.load("typodata/head.pt")
ALLV = head["visits"]
PV = [24, 29, 30, 32, 34, 36, 43, 44, 45, 46]
cols = [ALLV.index(v) for v in PV]
U = head["unembed"].float().to(dev); gamma, eps, cap = head["norm"].to(dev), head["eps"], head["softcap"]
start = torch.load("runU/lens.pt")
W0, b0 = start["W"][cols].float(), start["b"][cols].float()
H = W0.shape[-1]
PLANS = {
    "logit 24,36,43-46": "L24 L36 L43 L44 L45 L46",
    "T mid + E late": "T24 T29 T30 T32 T34 T36 E43 E44 E45 E46",
    "T mid + T late": "T24 T29 T30 T32 T34 T36 T43 T44 T45 T46",
    "T mid + L late": "T24 T29 T30 T32 T34 T36 L43 L44 L45 L46",
    "T late + E late(2)": "T32 T34 T36 T43 E44 T45 E46",
    "T34,36 + T late": "T34 T36 T43 T44 T45 T46",
}
base_a, base_y = [], []
g = torch.Generator().manual_seed(0)
for path in ("typodata/train.pt", "hopdata/train.pt", "rawlab/train.pt"):
    d = torch.load(path)
    pick = torch.randperm(d["acts"].shape[0], generator=g)[:12000]
    base_a.append(d["acts"][pick][:, cols].clone()); base_y.append(d["label"][pick].long())
    del d
base_a, base_y = torch.cat(base_a), torch.cat(base_y)
print("original examples kept in the mix:", base_a.shape[0], flush=True)


def label_of(word):
    for form in (" " + word, word, " " + word.capitalize(), word.capitalize()):
        ids = tok(form, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            return ids[0]
    return None


bank = []  # (family, item, acts [10, H], label or None, fold)
for fam in fams:
    items, acts = torch.load(f"diag_{fam}.pt"), torch.load(f"diagdata/{fam}.pt")["acts"][:, cols]
    n_lab = 0
    for n, it in enumerate(items):
        lab = label_of(it["word"]); n_lab += lab is not None
        bank.append((fam, it, acts[n], lab, n % 5))
    print(fam, len(items), "items,", n_lab, "with a one-token label", flush=True)
CONTROL = set(tok.all_special_ids); _key = {}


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
        if k in right: return "__right__"
        if k in wrong: return k
        if len(seen) == 10: break
    return None


def logits_of(y):
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return torch.tanh(y @ U.T / cap) * cap


def lens(W, b, k, h):
    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return logits_of(x @ W[k].T + b[k])


def train(rows, steps):
    W = torch.nn.Parameter(W0.clone().to(dev)); b = torch.nn.Parameter(b0.clone().to(dev))
    opt = torch.optim.Adam([W, b], lr=5e-5)
    ba = torch.stack([r[2] for r in rows]); by = torch.tensor([r[3] for r in rows])
    for step in range(steps):
        i1 = torch.randint(0, base_a.shape[0], (160,)); i2 = torch.randint(0, ba.shape[0], (96,))
        a = torch.cat([base_a[i1], ba[i2]]).to(dev); y = torch.cat([base_y[i1], by[i2]]).to(dev)
        opt.zero_grad(set_to_none=True)
        for k in range(len(PV)):
            F.cross_entropy(lens(W, b, k, a[:, k]), y).backward()
        opt.step()
    return W.detach(), b.detach()


def passes(rows, W, b):
    acts = torch.stack([r[2] for r in rows]).to(dev)
    votes = {}
    with torch.no_grad():
        for k, v in enumerate(PV):
            pt = lens(W, b, k, acts[:, k]).softmax(-1)
            h = acts[:, k].float(); pl = logits_of(h).softmax(-1)
            for kind, p in (("T", pt), ("L", pl), ("E", 0.5 * (pt + pl))):
                top = p.topk(20).indices.cpu()
                votes[(kind, v)] = [vote(r[1], top[n].tolist()) for n, r in enumerate(rows)]
    out = {}
    for pname, plan in PLANS.items():
        keys = [(p[0], int(p[1:])) for p in plan.split()]
        ok = []
        for n in range(len(rows)):
            tally = collections.Counter(votes[k][n] for k in keys if votes[k][n])
            right = tally.pop("__right__", 0)
            ok.append(right > max(tally.values(), default=0))
        out[pname] = ok
    return out


STEPS = 400
score = collections.defaultdict(lambda: collections.defaultdict(list))
for fold in range(5):
    tr = [r for r in bank if r[4] != fold and r[3] is not None]
    te = [r for r in bank if r[4] == fold]
    W, b = train(tr, STEPS)
    for tag, (Wx, bx) in (("before", (W0.to(dev), b0.to(dev))), ("after ", (W, b))):
        res = passes(te, Wx, bx)
        for pname, ok in res.items():
            for r, o in zip(te, ok):
                score[(tag, pname)][r[0]].append(o)
    print("fold", fold, "done", flush=True)
print("\nheld-out pass rate (5-fold), plan x family; 'before' = the lens before seeing any bank item")
print("".ljust(30) + " ".join(f[:14].rjust(15) for f in fams))
for (tag, pname), per in score.items():
    if tag == "before" and pname not in ("logit 24,36,43-46", "T mid + E late"):
        continue
    print(f"{tag} {pname}".ljust(30) + " ".join(f"{sum(per[f]) / max(1, len(per[f])):.2f}".rjust(15) for f in fams))
W, b = train([r for r in bank if r[3] is not None], STEPS)
torch.save({"visits": PV, "W": W.half().cpu(), "b": b.half().cpu()}, out_path)
print("done")
