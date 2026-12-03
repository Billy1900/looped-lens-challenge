"""Translator and logit lens averaged on the same visit and position (L): does it help?
    CUDA_VISIBLE_DEVICES=<gpu> python eval_ens.py runP4 0.3     -> runP4/evaltop_ens0.3.pt
alpha is the logit lens's share of the probability."""
import sys, torch
run, alpha = sys.argv[1], float(sys.argv[2])
dev = "cuda:0"
head = torch.load("posdata/head.pt"); d = torch.load(f"{run}/lens.pt")
V = d["visits"]; U = head["unembed"].float().to(dev); gamma, eps, cap = head["norm"].to(dev), head["eps"], head["softcap"]
ev = torch.load("posdata/eval.pt")["acts"][:, 2]
out = torch.zeros(ev.shape[0], 3, len(V), 20, dtype=torch.int32)


def unembed(y):
    y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return (torch.tanh(y @ U.T / cap) * cap).softmax(-1)


with torch.no_grad():
    for k, v in enumerate(V):
        if v < 43:
            continue
        W, b = d["W"][0, k].float().to(dev), d["b"][0, k].float().to(dev)
        for i in range(0, ev.shape[0], 128):
            h = ev[i : i + 128, k].float().to(dev)
            x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
            p = (1 - alpha) * unembed(x @ W.T + b) + alpha * unembed(h)
            out[i : i + 128, 2, k] = p.topk(20).indices.int().cpu()
torch.save({"visits": V, "top": out}, f"{run}/evaltop_ens{alpha}.pt")
