"""Prompt format shared by the prompting arm and the QLoRA arm, plus the
label trie used to constrain generation to the valid category names."""

SYSTEM = (
    "You are classifying consumer complaints sent to the U.S. Consumer Financial "
    "Protection Bureau. Read the complaint and answer with the single financial "
    "product it is about. Answer with exactly one of these category names and "
    "nothing else:\n{categories}"
)


def system_prompt(labels):
    return SYSTEM.format(categories="\n".join(f"- {l}" for l in labels))


def truncate(tok, text, max_tokens):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text
    return tok.decode(ids[:max_tokens])


def messages(labels, text, examples=()):
    """Chat messages. `examples` is a list of (text, label) for few-shot."""
    msgs = [{"role": "system", "content": system_prompt(labels)}]
    for ex_text, ex_label in examples:
        msgs.append({"role": "user", "content": f"Complaint:\n{ex_text}"})
        msgs.append({"role": "assistant", "content": ex_label})
    msgs.append({"role": "user", "content": f"Complaint:\n{text}"})
    return msgs


def prompt_text(tok, labels, text, examples=()):
    return tok.apply_chat_template(messages(labels, text, examples), tokenize=False,
                                   add_generation_prompt=True)


# ------------------------------------------------------------ constrained decoding
def label_token_ids(tok, labels):
    """Token ids of each label as the assistant's answer, ending with EOS."""
    eos = tok.eos_token_id
    return [tok(l, add_special_tokens=False)["input_ids"] + [eos] for l in labels]


def build_trie(seqs):
    """Map each prefix (tuple) to the set of allowed next tokens."""
    allowed = {}
    for s in seqs:
        for i in range(len(s)):
            allowed.setdefault(tuple(s[:i]), set()).add(s[i])
    return {k: sorted(v) for k, v in allowed.items()}


def decode_label(gen_ids, seqs, eos):
    """Map generated ids back to a label index (prefix match; -1 if none)."""
    g = []
    for t in gen_ids:
        g.append(int(t))
        if t == eos:
            break
    for i, s in enumerate(seqs):
        if s == g:
            return i
    for i, s in enumerate(seqs):
        if s[:len(g)] == g:
            return i
    return -1
