"""Which vocabulary tokens name a target word, as the leaderboard's judge counts it: a token
that writes the whole word, or, for a word that is not one token, a token of 4+ letters that
the word starts with."""
import collections

_prefix = None


def prefix_tokens(tok, word):
    """Ids of tokens of 4+ letters that `word` starts with (shorter than the word itself)."""
    global _prefix
    if _prefix is None:
        _prefix = collections.defaultdict(list)
        for i in range(len(tok)):
            t = tok.decode([i]).strip().lower()
            if len(t) >= 4 and t.isalpha(): _prefix[t].append(i)
    w = word.lower()
    return [i for n in range(4, len(w)) for i in _prefix.get(w[:n], [])]


def whole_tokens(tok, word):
    found = set()
    for w in {word, word.lower(), word.capitalize(), word.title()}:
        for s in (w, " " + w):
            t = tok(s, add_special_tokens=False)["input_ids"]
            if len(t) == 1: found.add(t[0])
    return found
