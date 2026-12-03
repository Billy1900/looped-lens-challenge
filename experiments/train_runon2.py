"""Fit run-on readouts: one low-rank edit of one state per layer visit, read through the
model's own remaining layers.

    CUDA_VISIBLE_DEVICES=<gpu> python train_runon.py run_dir --train a.pt,b.pt,... --eval x.pt,y.pt
        [--visits 36,37,38,39,40] [--steps 4000] [--prompts 8] [--rank 32] [--lr 1e-3] [--init maps.pt]

For the state x leaving a visit at the read position (the prompt's last token):

    u  = x / rms(x)
    x' = rms(x) * (u + (u A) B + b)

x' replaces x at that one position, and the frozen model runs on: the rest of the loop's pass,
the six layers after the loop, the final norm and the unembedding. The readout is the model's
final distribution at that position. With B and b at zero it is the model's own next token.
A, B and b are trained by backpropagation through the frozen layers, with cross-entropy on
the tokens that write the item's target (every one-token spelling of it).

Each --train file is one family: a list of {"ids", "word", ...}; a prompt's family is drawn
evenly. Every prompt of a step is repeated once per visit, each copy edited at its own visit,
so all visits train in the same forward passes and never interact (rows are independent).
Each --eval file is a list of {"ids", "word", "options", ["aliases"]}; printed per visit: the
share of readouts naming the right option / a wrong one, and the pass rate of the whole list
under the challenge's voting rule.
"""
import argparse, collections, json, math, os, random, time
import torch
import targets
from nnsight import TransformersModel

p = argparse.ArgumentParser()
p.add_argument("run_dir"); p.add_argument("--train", default=""); p.add_argument("--eval", default="")
p.add_argument("--visits", default="36,37,38,39,40"); p.add_argument("--steps", type=int, default=4000)
p.add_argument("--prompts", type=int, default=8); p.add_argument("--rank", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--init", default=""); p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--max_eval", type=int, default=300); p.add_argument("--max_len", type=int, default=160)
p.add_argument("--seed", type=int, default=0); p.add_argument("--accum", type=int, default=1)
args = p.parse_args()
os.makedirs(args.run_dir, exist_ok=True)
VISITS = [int(v) for v in args.visits.split(",")]
V = len(VISITS)
rng = random.Random(args.seed); torch.manual_seed(args.seed)

if os.environ.get("SPLIT"):  # no single GPU has room: spread the model over the visible ones
    room = {i: f"{torch.cuda.mem_get_info(i)[0] // 2**30 - 12}GiB" for i in range(torch.cuda.device_count())}
    if os.environ.get("MAXMEM"):  # e.g. "30,30": how much of the model each visible GPU takes, leaving the rest for the batch
        room = {i: f"{g}GiB" for i, g in enumerate(os.environ["MAXMEM"].split(","))}
    model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map="auto", max_memory=room, dispatch=True)
else:
    model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
if os.environ.get("EXPERTS"):  # "grouped_mm" needs far less memory than the default, which copies expert weights per token
    hf.set_experts_implementation(os.environ["EXPERTS"]); print("experts:", os.environ["EXPERTS"], flush=True)
for q in hf.parameters():
    q.requires_grad_(False)
cfg = hf.config.text_config
start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
looped = end - start
H = cfg.hidden_size
layers = hf.model.language_model.layers
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0


def address(visit):
    if visit < start: return visit, 0
    if visit < start + looped * passes: return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


ADDRESS = {address(v): k for k, v in enumerate(VISITS)}
dev0 = "cuda:0"
A = torch.nn.Parameter(torch.randn(V, H, args.rank, device=dev0) / math.sqrt(H))
B = torch.nn.Parameter(torch.zeros(V, args.rank, H, device=dev0))
b = torch.nn.Parameter(torch.zeros(V, H, device=dev0))
if args.init:
    saved = torch.load(args.init)
    assert saved["visits"] == VISITS, saved["visits"]
    with torch.no_grad():
        A.copy_(saved["A"].float()); B.copy_(saved["B"].float()); b.copy_(saved["b"].float())
opt = torch.optim.AdamW([A, B, b], lr=args.lr, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50))

state = {"calls": {}, "positions": None, "on": True}


def make_hook(i):
    def hook(module, inputs, output):
        c = state["calls"].get(i, 0); state["calls"][i] = c + 1
        k = ADDRESS.get((i, c))
        if k is None or not state["on"]:
            return None
        pos = state["positions"]                       # [rows]; row r is edited at visit r % V
        rows = torch.arange(k, output.shape[0], V)
        at = pos[rows].to(output.device); rows = rows.to(output.device)
        x = output[rows, at].float()
        scale = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        u = x / scale
        Ak, Bk, bk = A[k].to(x.device), B[k].to(x.device), b[k].to(x.device)
        new = (scale * (u + (u @ Ak) @ Bk + bk)).to(output.dtype)
        out = output.clone()
        out[rows, at] = new
        return out
    return hook


for i, layer in enumerate(layers):
    layer.register_forward_hook(make_hook(i))


def run(seqs):
    """Final logits at the last token of each prompt, one row per (prompt, visit): [len(seqs) * V, vocabulary].

    The prompts of a call have one length. Only the read position depends on the edit (attention
    is causal), so the prompt up to its last token is run once without gradients, and the last
    token alone is then run on its cache, with the edits and with gradients."""
    assert len({len(s) for s in seqs}) == 1
    ids = torch.tensor(seqs).repeat_interleave(V, 0).to("cuda:0")
    on = state["on"]; state["on"] = False
    with torch.no_grad():
        if os.environ.get("FASTCACHE"):  # run each prompt once and copy its cache for the V rows
            cache = hf.model(input_ids=ids[::V, :-1], use_cache=True).cache
            cache.reorder_cache(torch.arange(len(seqs), device="cuda:0").repeat_interleave(V))  # index_select: keys, values and convolution states
        else:
            cache = hf.model(input_ids=ids[:, :-1], use_cache=True).cache
    state["on"] = on; state["calls"] = {}; state["positions"] = torch.zeros(len(ids), dtype=torch.long)
    hidden = hf.model(input_ids=ids[:, -1:], cache=cache, use_cache=True)[0]
    return hf.logit_softcap(hf.lm_head(hidden[:, 0].to(hf.lm_head.weight.device)).float())


def run_full(seqs):
    """The same without the cache, as a check."""
    ids = torch.tensor(seqs).repeat_interleave(V, 0).to("cuda:0")
    state["calls"] = {}; state["positions"] = torch.full((len(ids),), ids.shape[1] - 1, dtype=torch.long)
    hidden = hf.model(input_ids=ids, use_cache=False)[0]
    return hf.logit_softcap(hf.lm_head(hidden[:, -1].to(hf.lm_head.weight.device)).float())


_forms = {}
TRANSLATIONS = json.load(open(os.environ["TRANSLATIONS"])) if os.environ.get("TRANSLATIONS") else {}


def forms(word):
    """Every one-token spelling of a target; failing that, one-token spellings of a name's longer
    words; failing that, tokens of 4+ letters that the word (or one of those words) starts with."""
    if word not in _forms:
        found = targets.whole_tokens(tok, word)
        parts = [w for w in word.replace("-", " ").split() if len(w) >= 4]
        if not found and len(parts) > 1:
            for w in parts: found |= targets.whole_tokens(tok, w)
        if not found:
            for w in parts or [word]: found |= set(targets.prefix_tokens(tok, w))
            for t in TRANSLATIONS.get(word.lower(), []):  # one-token translations, which the judge also accepts
                for s in (t, " " + t):
                    i = tok(s, add_special_tokens=False)["input_ids"]
                    if len(i) == 1: found.add(i[0])
        _forms[word] = sorted(found)
    return _forms[word]


CONTROL = set(tok.all_special_ids); _key = {}
CONTROL_IDS = sorted(CONTROL | {i for t, i in tok.get_vocab().items() if t.startswith("<|") and t.endswith("|>")})


def key(i):
    if i not in _key:
        t = tok.decode([i]); _key[i] = None if i in CONTROL or (t.startswith("<|") and t.endswith("|>")) or not t.strip() else t.strip().lower()
    return _key[i]


def vote(item, ids):
    right = {item["word"].lower(), *[a.lower() for a in item.get("aliases", [])]}
    wrong = {str(o).lower() for o in item["options"]} - right
    other = {t.lower(): o for o in wrong for t in TRANSLATIONS.get(o, [])}
    said = {t.lower() for t in TRANSLATIONS.get(item["word"].lower(), [])}
    seen = []
    for i in ids:
        k = key(i)
        if k is None or k in seen: continue
        seen.append(k)
        if k in right or k in said: return item["word"].lower()
        if k in wrong: return k
        if k in other: return other[k]
        if len(k) >= 4:
            starts = [o for o in right | wrong if o.startswith(k)]
            if len(starts) == 1: return item["word"].lower() if starts[0] in right else starts[0]
        if len(seen) == 10: break
    return None


def evaluate(tag, sets):
    was = state["on"]
    for name, items in sets:
        items = items[: args.max_eval]
        votes = []
        order = sorted(range(len(items)), key=lambda n: len(items[n]["ids"]))
        with torch.no_grad():
            groups = []
            for n in order:
                if groups and len(groups[-1]) < 8 and len(items[groups[-1][0]]["ids"]) == len(items[n]["ids"]): groups[-1].append(n)
                else: groups.append([n])
            for batch in groups:
                top = run([items[n]["ids"] for n in batch]).topk(40).indices.cpu().view(len(batch), V, 40)
                for j, n in enumerate(batch):
                    votes.append((n, [vote(items[n], top[j, k].tolist()) for k in range(V)]))
        right = [sum(v[k] == items[n]["word"].lower() for n, v in votes) for k in range(V)]
        wrong = [sum(v[k] not in (None, items[n]["word"].lower()) for n, v in votes) for k in range(V)]
        passed = 0
        for n, v in votes:
            count = collections.Counter(x for x in v if x is not None)
            gold = count.pop(items[n]["word"].lower(), 0)
            passed += gold > max(count.values(), default=0)
        print(f"[{tag}] {name} n={len(items)} pass {passed / len(items):.3f} | right/wrong% " + " ".join(f"{v}:{round(100 * right[k] / len(items))}/{round(100 * wrong[k] / len(items))}" for k, v in enumerate(VISITS)), flush=True)
    state["on"] = was


def load(path):
    items = torch.load(path)
    for it in items:
        if "ids" not in it: it["ids"] = tok(it["text"], add_special_tokens=False)["input_ids"]
    items = [it for it in items if len(it["ids"]) <= args.max_len]
    return os.path.basename(path).replace(".pt", ""), items


evals = [load(q) for q in args.eval.split(",") if q]
families = []
for q in args.train.split(","):
    if not q: continue
    name, items = load(q)
    items = [it for it in items if name.startswith("self_") or forms(it["word"])]
    families.append((name, items)); print("family", name, len(items), flush=True)

by_length = {}
for name, items in families:
    by_length[name] = collections.defaultdict(list)
    for n, it in enumerate(items): by_length[name][len(it["ids"])].append(n)
with torch.no_grad():  # the cached forward against the plain one, with the edits as initialised
    probe = [(evals[0][1] if evals else families[0][1])[0]["ids"]] * 2
    one, two = run(probe), run_full(probe)
    print("cache check: top-1 agree", (one.argmax(-1) == two.argmax(-1)).float().mean().item(), "max |diff|", (one - two).abs().max().item(), "of", two.abs().max().item(), flush=True)
if evals:
    state["on"] = False; evaluate("model", evals); state["on"] = True
    if args.init: evaluate("init", evals)


def save():
    for name in ("maps.pt", f"maps_{step}.pt"):
        torch.save({"visits": VISITS, "A": A.detach().cpu(), "B": B.detach().cpu(), "b": b.detach().cpu(), "args": vars(args)}, f"{args.run_dir}/{name}")


t0 = time.time(); running = torch.zeros(V); per_family = collections.defaultdict(list)
for step in range(1, args.steps + 1 if families else 1):
    name, items = rng.choice(families)
    same = by_length[name][len(rng.choice(items)["ids"])]
    picks = [(name, items[n]) for n in (rng.sample(same, args.prompts) if len(same) >= args.prompts else rng.choices(same, k=args.prompts))]
    own = {}
    mine = [n for n, (name, _) in enumerate(picks) if name.startswith("self_")]
    if mine:  # a family with no label: the target is the model's own next token, so the edit learns to leave it alone
        state["on"] = False
        with torch.no_grad():
            clean = run([picks[n][1]["ids"] for n in mine])[::V]
        state["on"] = True
        clean[:, CONTROL_IDS] = -1e9
        own = dict(zip(mine, clean.argmax(-1).tolist()))
    logp = run([it["ids"] for _, it in picks]).log_softmax(-1).view(args.prompts, V, -1)
    loss = 0
    for n, (name, it) in enumerate(picks):
        target = torch.tensor([own[n]] if n in own else sorted({t for w in [it["word"], *it.get("aliases", [])] for t in forms(w)}), device=logp.device)
        item_loss = -torch.logsumexp(logp[n][:, target], dim=-1)          # [V]
        loss = loss + item_loss.sum() / args.prompts
        running += item_loss.detach().cpu() / args.prompts; per_family[name].append(item_loss.detach().mean().item())
    (loss / args.accum).backward()
    if step % args.accum == 0:  # several small batches per update, when memory is short
        torch.nn.utils.clip_grad_norm_([A, B, b], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if step % 100 == 0:
        fam = " ".join(f"{name[:10]}:{sum(v) / len(v):.2f}" for name, v in sorted(per_family.items()))
        print(f"step {step} {round(time.time() - t0)}s CE " + " ".join(f"{v}:{running[k] / 100:.2f}" for k, v in enumerate(VISITS)) + " | " + fam, flush=True)
        running.zero_(); per_family.clear()
    if step % args.eval_every == 0 or step == args.steps:
        save()
        if evals: evaluate(f"step {step}", evals)
print("done")
