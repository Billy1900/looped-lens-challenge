"""Longer-trained probes for the first-step value on the saved states (arithpos/train.pt):
linear and one-hidden-layer, at every (position, visit). Held-out accuracy over 100 values."""
import torch, torch.nn.functional as F
d = torch.load("arithpos/train.pt"); acts, y = d["acts"], d["value"].cuda()
N = acts.shape[0]; perm = torch.randperm(N, generator=torch.Generator().manual_seed(0)); n_tr = int(0.85 * N)
tr, te = perm[:n_tr].cuda(), perm[n_tr:].cuda()
print("examples", N, "visits", d["visits"])
for kind in ("linear", "mlp"):
    print(kind)
    for p, pname in enumerate(d["positions"]):
        cells = []
        for v in range(len(d["visits"])):
            x = acts[:, p, v].float().cuda(); x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
            net = torch.nn.Linear(2304, 100).cuda() if kind == "linear" else torch.nn.Sequential(torch.nn.Linear(2304, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 100)).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
            for step in range(1500):
                idx = tr[torch.randint(0, n_tr, (512,), device="cuda")]
                opt.zero_grad(); F.cross_entropy(net(x[idx]), y[idx]).backward(); opt.step()
            with torch.no_grad():
                cells.append(f"{(net(x[te]).argmax(-1) == y[te]).float().mean().item():.2f}")
        print(f"  {pname:6s} " + " ".join(cells), flush=True)
