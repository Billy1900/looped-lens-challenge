"""maps.pt of train_runon.py -> the safetensors file the entry fetches: A<visit>, B<visit>, b<visit>.
python export_runon.py maps.pt out.safetensors [visits, e.g. 36,37,38,39,40]"""
import sys, torch
from safetensors.torch import save_file
d = torch.load(sys.argv[1])
keep = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else d["visits"]
out = {}
for k, v in enumerate(d["visits"]):
    if v in keep:
        out[f"A{v}"], out[f"B{v}"], out[f"b{v}"] = d["A"][k].float().contiguous(), d["B"][k].float().contiguous(), d["b"][k].float().contiguous()
save_file(out, sys.argv[2], metadata={"visits": ",".join(str(v) for v in keep), "form": "x' = rms(x) * (u + (u A) B + b), u = x / rms(x); state leaving the visit at the read position; the frozen model runs on"})
print(sorted(out), {k: tuple(t.shape) for k, t in list(out.items())[:3]})
