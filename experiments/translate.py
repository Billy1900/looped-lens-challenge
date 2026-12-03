"""One-token translations of target words that are not one token in English.

    CUDA_VISIBLE_DEVICES=<gpu> python translate.py practice.jsonl translations.json max_per_file file.pt [file.pt ...]

The leaderboard's judge counts a faithful translation of an option, in any language, as naming
it. A word such as "uncomfortable" or "sunflower" has no token of its own, so a readout can
name it only that way. Inkling itself is asked, in a chat turn, for the word in each of several
languages; a translation is kept only if the model writes it as ONE token and then ends its
reply. The trainer adds these tokens to the targets of such words, and the local scorer counts
them, for right and wrong options alike."""
import collections, json, random, sys
import torch
from nnsight import TransformersModel
import targets

LANGS = ["Chinese", "Japanese", "Russian", "Spanish", "German", "French", "Korean"]
practice = json.loads(open(sys.argv[1]).readline())
HEAD, TAIL = practice["model_input"].split(practice["prompt"])
out_path, cap = sys.argv[2], int(sys.argv[3])
model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval(); tok = model.tokenizer
hf.set_experts_implementation("grouped_mm")
rng = random.Random(3)
words = []
for path in sys.argv[4:]:
    items = torch.load(path)
    ws = {str(x) for it in items for x in [it["word"], *it.get("options", [])]}
    ws = sorted(w for w in ws if any(c.isalpha() for c in w) and len(w) <= 30 and not targets.whole_tokens(tok, w))
    rng.shuffle(ws); words += ws[:cap]
    print(path, len(ws), "words without a token of their own", flush=True)
words = sorted(set(words)); print(len(words), "words", flush=True)
control = {i for t, i in tok.get_vocab().items() if t.startswith("<|") and t.endswith("|>")} | set(tok.all_special_ids)
stops = control | {i for i in range(len(tok)) if tok.decode([i]).strip() in ("", ".", "。", "!", "！")}
found = collections.defaultdict(list)


@torch.no_grad()
def step(ids, cache=None):
    o = hf.model(input_ids=ids, cache=cache, use_cache=True)
    return hf.logit_softcap(hf.lm_head(o[0][:, -1]).float()).argmax(-1), o.cache


for lang in LANGS:
    prompts = [tok(HEAD + f'What is the {lang} word for "{w}"? Reply with only that word, nothing else.' + TAIL + "<|content_text|>", add_special_tokens=False)["input_ids"] for w in words]
    by_len = collections.defaultdict(list)
    for n, p in enumerate(prompts): by_len[len(p)].append(n)
    kept = 0
    for L, group in by_len.items():
        for s in range(0, len(group), 96):
            part = group[s : s + 96]
            first, cache = step(torch.tensor([prompts[n] for n in part], device="cuda:0"))
            second, _ = step(first[:, None], cache)
            for n, a, b in zip(part, first.tolist(), second.tolist()):
                t = tok.decode([a]).strip(); w = words[n]
                if a in control or b not in stops or not t or not any(c.isalpha() for c in t): continue
                latin = t.isascii()
                if lang in ("Chinese", "Japanese", "Russian", "Korean") and latin: continue
                if latin and (len(t) < 4 or w.lower().startswith(t.lower())): continue
                found[w.lower()].append(t); kept += 1
    json.dump(found, open(out_path, "w"), ensure_ascii=False)
    print(lang, kept, "of", len(words), "| words with any:", len(found), flush=True)
for w in list(found)[:40]: print(w, found[w])
print("done")
