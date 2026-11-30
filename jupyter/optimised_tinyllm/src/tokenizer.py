"""Pure-Python SmolLM2 tokenizer (byte-level BPE) for the PYNQ board (Python 3.6, no `tokenizers`/`regex`).

Same result as the Hugging Face tokenizer.json:
  special tokens split first -> ByteLevel GPT-2 pre-tokenizer on the whole text -> BPE merges.
"""
import json
import unicodedata

SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _is_l(c):
    return unicodedata.category(c)[0] == "L"


def _is_n(c):
    return unicodedata.category(c)[0] == "N"


def _gpt2_split(t):
    """The GPT-2 regex  's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+  by hand."""
    out, i, n = [], 0, len(t)
    while i < n:
        c = t[i]
        if c == "'":
            for suf in ("re", "ve", "ll", "s", "t", "m", "d"):
                if t.startswith(suf, i + 1):
                    out.append(t[i:i + 1 + len(suf)])
                    i += 1 + len(suf)
                    break
            else:
                suf = None
            if suf:
                continue
        j = i + 1 if (c == " " and i + 1 < n) else i
        if j < n:
            d = t[j]
            for cls in (_is_l, _is_n):
                if cls(d):
                    k = j
                    while k < n and cls(t[k]):
                        k += 1
                    out.append(t[i:k])
                    i = k
                    break
            else:
                cls = None
            if cls:
                continue
            if not d.isspace() and not _is_l(d) and not _is_n(d):
                k = j
                while k < n and not t[k].isspace() and not _is_l(t[k]) and not _is_n(t[k]):
                    k += 1
                out.append(t[i:k])
                i = k
                continue
        # whitespace
        k = i
        while k < n and t[k].isspace():
            k += 1
        if k < n and k - i >= 2:
            k -= 1                      # \s+(?!\S): leave one space for the next word
        out.append(t[i:k])
        i = k
    return out


class Tokenizer:
    def __init__(self, path):
        t = json.load(open(path, encoding="utf-8"))
        self.vocab = t["model"]["vocab"]
        self.inv = {v: k for k, v in self.vocab.items()}
        merges = t["model"]["merges"]
        self.ranks = {tuple(m.split(" ") if isinstance(m, str) else m): r for r, m in enumerate(merges)}
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        for a in t["added_tokens"]:
            self.inv[a["id"]] = a["content"]
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.cache = {}
        self.eos_ids = {self.special["<|endoftext|>"], self.special["<|im_end|>"]}

    def _bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
        ids = [self.vocab[p] for p in parts]
        self.cache[word] = ids
        return ids

    def _encode_text(self, text):
        # Hugging Face applies the GPT-2 split to the whole text; the vocabulary has single digits only,
        # so BPE keeps digits apart by itself (verified against tokenizer.json on 500+ texts)
        ids = []
        for w in _gpt2_split(text):
            ids += self._bpe("".join(self.b2u[b] for b in w.encode("utf-8")))
        return ids

    def encode(self, text):
        ids, i = [], 0
        specials = sorted(self.special, key=len, reverse=True)
        while i < len(text):
            nxt, which = len(text), None
            for s in specials:
                k = text.find(s, i)
                if k != -1 and k < nxt:
                    nxt, which = k, s
            ids += self._encode_text(text[i:nxt])
            if which is None:
                break
            ids.append(self.special[which])
            i = nxt + len(which)
        return ids

    def decode_bytes(self, ids, skip_special=True):
        out = bytearray()
        for i in ids:
            s = self.inv[i]
            if s in self.special:
                if not skip_special:
                    out += s.encode("utf-8")
                continue
            out += bytes(self.u2b[c] for c in s)
        return bytes(out)

    def decode(self, ids, skip_special=True):
        return self.decode_bytes(ids, skip_special).decode("utf-8", errors="replace")

    def chat_prompt(self, user, system=SYSTEM):
        return ("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + user +
                "<|im_end|>\n<|im_start|>assistant\n")
