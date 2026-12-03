"""A token lens, written as functions that run inside an NDIF trace.

A lens here takes ``h``, the state entering one layer visit at the read position (a tensor of
shape [hidden]), and returns scores over the vocabulary ([vocabulary]). Everything in these
functions executes on NDIF; only the top ten token ids per visit are sent back.
"""


def layers(model):
    """The decoder layers: 24 of them, of which 6 to 17 run three times per forward pass."""
    return model.model.language_model.layers


def visit_address(config, visit: int) -> tuple[int, int]:
    """Where a layer visit happens: which layer, and which of that layer's runs (0, 1 or 2).

    One token passes through 48 visits, numbered 0 to 47 in the order they run: layers 0-5 once,
    then layers 6-17 three times over, then layers 18-23 once. ``config`` is the model's text
    configuration, which holds those numbers.
    """
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    looped = end - start
    if not 0 <= visit < config.num_hidden_layers + looped * (passes - 1):
        raise ValueError(f"there is no layer visit {visit}")
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def logit_lens(model, h):
    """The model's own final norm and unembedding, applied early. No trained weights.

    The model also soft-caps its logits, which does not change their order, so it is left out.
    """
    return model.lm_head(model.model.language_model.norm(h))


def translate(model, h, weight, bias):
    """A translator lens: an affine map fitted for one layer visit, then the model's own final
    norm and unembedding.

    Two sets of maps are published (see main.py for which prompt meets which). Both were fitted
    on states of this model at the last token of prompts written for the purpose, none of them
    a scored question. The state is scaled to unit root-mean-square before the map, since
    visits differ widely in norm. ``weight`` is
    [hidden, hidden] and ``bias`` [hidden], as fetched: they are moved here to the device of
    the state they meet.
    """
    import torch

    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    y = x @ weight.to(x.device).float().T + bias.to(x.device).float()
    return logit_lens(model, y.to(h.dtype))


def translate_nonlinear(model, h, weight, bias, up, up_bias, down):
    """A translator with a one-hidden-layer residual beside its affine map:
    W x + b + down(gelu(up x + up_bias)), then the model's own final norm and unembedding."""
    import torch

    x = h.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    device = x.device
    hidden = torch.nn.functional.gelu(x @ up.to(device).float().T + up_bias.to(device).float())
    y = x @ weight.to(device).float().T + bias.to(device).float() + hidden @ down.to(device).float().T
    return logit_lens(model, y.to(h.dtype))


def pair(model, h, weights, group: str, visit: int, cap: float):
    """Two translators on the same state as one readout: the mean of their probabilities.
    ``weights`` holds the affine one under "<group>." and the nonlinear one under "<group>n."."""
    import torch

    def probabilities(scores):
        return (torch.tanh(scores.float() / cap) * cap).softmax(-1)

    first = translate(model, h, weights[f"{group}.W{visit}"], weights[f"{group}.b{visit}"])
    n = f"{group}n."
    second = translate_nonlinear(model, h, weights[f"{n}W{visit}"], weights[f"{n}b{visit}"], weights[f"{n}V1{visit}"], weights[f"{n}c1{visit}"], weights[f"{n}V2{visit}"])
    return 0.5 * (probabilities(first) + probabilities(second))


def ensemble(model, h, weight, bias, cap: float):
    """The translator and the logit lens on the same state, as one readout: the mean of their
    probabilities. ``cap`` is the model's soft cap on logits, which matters here because the
    two are averaged as probabilities and not only ranked."""
    import torch

    def probabilities(scores):
        return (torch.tanh(scores.float() / cap) * cap).softmax(-1)

    return 0.5 * (probabilities(translate(model, h, weight, bias)) + probabilities(logit_lens(model, h)))


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors.

    The weights are published on
    the Hugging Face Hub as a safetensors file, and this is called at the top of the session, before
    any trace, so that they are fetched once per request and never travel in it. The file is read
    straight into memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of
    its own, so a private repository needs yours passed as ``token``.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())
