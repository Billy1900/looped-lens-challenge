import sys, torch
from transformers import AutoTokenizer
dev = "cuda:0"; tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
head = torch.load("typodata/head.pt"); ALLV = head["visits"]
U = head["unembed"].float().to(dev); gamma, eps = head["norm"].to(dev), head["eps"]
import os
A = torch.load(os.environ.get("AFF", "runP4/lens.pt"))
for fam in sys.argv[1:]:
    items, acts = torch.load(f"diag_{fam}.pt"), torch.load(f"diagdata/{fam}.pt")["acts"]
    for v in (45,):
        h = acts[:, ALLV.index(v)].float().to(dev); x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        k = A["visits"].index(v); y = x @ A["W"][0, k].float().to(dev).T + A["b"][0, k].float().to(dev)
        y = gamma * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
        top = (y @ U.T).topk(8).indices.cpu()
        for n, it in enumerate(items):
            toks = [tok.decode([t]) for t in top[n].tolist()]
            right = {it["word"].lower(), *[a.lower() for a in it["aliases"]]}
            if not any(t.strip().lower() in right for t in toks[:3]):
                print(fam[11:], "|", it["text"].split("<|content_text|>")[-1][:60], "| gold", it["word"], it["aliases"][:3], "| opts", it["options"][:4], "| lens", toks[:6])
