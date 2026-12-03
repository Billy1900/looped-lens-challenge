"""What word does the model itself answer with? For the chat training prompts of
make_prompts3/4 (each ends with <|content_text|>), write three tokens greedily and keep them.

    [SPLIT=1] CUDA_VISIBLE_DEVICES=<gpus> python collect_word.py prompts3.pt posdata3/words.pt

The order matches collect_pos.py's train order (by length, then as stored), so words.pt lines
up with posdata3/train.pt. The lens is then trained toward the one-token form of that word.
"""
import os, sys, time
import torch
from nnsight import TransformersModel

src, dst = sys.argv[1:3]
if os.environ.get("SPLIT"):
    room = {i: f"{torch.cuda.mem_get_info(i)[0] // 2**30 - 7}GiB" for i in range(torch.cuda.device_count())}
    model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map="auto", max_memory=room, dispatch=True)
else:
    model = TransformersModel("thinkingmachines/Inkling-2-Mini", device_map={"": 0}, dispatch=True)
hf = model._module.eval()
seqs = [ids for _, group in sorted(torch.load(src).items()) for ids in group]
out = torch.zeros(len(seqs), 3, dtype=torch.int32)
order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
t0, i = time.time(), 0
with torch.no_grad():
    while i < len(order):
        L = len(seqs[order[i]]); batch = []
        while i < len(order) and len(seqs[order[i]]) == L and len(batch) < 64:
            batch.append(order[i]); i += 1
        ids = torch.tensor([seqs[n] for n in batch], device="cuda:0")
        for step in range(3):
            nxt = hf(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[:, -1].argmax(-1).to(ids.device)
            out[batch, step] = nxt.int().cpu()
            ids = torch.cat([ids, nxt[:, None]], 1)
        if (i // 64) % 100 == 0:
            print(i, len(order), round(time.time() - t0), "s", repr(model.tokenizer.decode(out[batch[0]].tolist())), flush=True)
torch.save(out, dst)
print("done", len(seqs))
