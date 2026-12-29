#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Writes data/tok_MODEL.json.xz: prompts and reference continuations of data/suite.json as token ids of one model.

  python3 make_tokens.py suite.json MODEL TOKENIZER OUT        TOKENIZER: tokenizer.json, or a folder with vocab.json, merges.txt and pattern.json

The same text can be cut into tokens in several ways, and models have their habits: some end a sentence with ".\n\n" where the reference has ".\n". So for every token that decides whether an answer is
right the file also lists the tokens that are as good: longer ones that agree with the reference text, and at the end of the answer also ones that go on with more line breaks, or with the bracket
behind the letter in "(B)". Shorter tokens do not count, because they usually begin another word.

The programs that run on the compute hosts need nothing but these files and numpy.
"""
import bisect, hashlib, json, lzma, sys
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

EOS = {'olmoe': [50279], 'qwen35': [248044, 248046], 'qwen4': [248044, 248046], 'glimmer': [200001, 200008]}
BOS = {'glimmer': [200000]}

MOST = dict(code=56, chat=48)      # longer continuations are cut off here


def load(p):
    p = Path(p)
    if p.is_file(): return Tokenizer.from_file(str(p))
    v = json.loads((p / 'vocab.json').read_text(encoding='utf-8')); m = [tuple(l.split(' ')) for l in (p / 'merges.txt').read_text(encoding='utf-8').split('\n') if l and not l.startswith('#version')]
    t = Tokenizer(models.BPE(vocab=v, merges=m)); t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(json.loads((p / 'pattern.json').read_text())), 'isolated'), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]); t.decoder = decoders.ByteLevel(); return t


B = b''.join


def alphabet():
    """the characters that byte-level vocabularies use for the 256 bytes"""
    b = [*range(33, 127), *range(161, 173), *range(174, 256)]; c = b[:]; n = 0
    for i in range(256):
        if i not in b: b.append(i); c.append(256 + n); n += 1
    return {chr(x): y for x, y in zip(c, b)}


def equals(table, items, S):
    """lists of token ids, and for each text the number of the list (from 1, 0: none) at each of its deciding places"""
    order = sorted((t, i) for i, t in enumerate(table) if t); keys = [t for t, _ in order]; same = {}; lists, number, also = [], {}, []
    for t, i in order: same.setdefault(t, []).append(i)
    for x, (_, q, n) in zip(S['items'], items):
        row = []
        for j in range(len(q) - n, len(q)) if x['suite'] not in ('code', 'planning', 'chat', 'prose') else ():
            ref, rest = table[q[j]], B(table[i] for i in q[j:]); good = {i for k in range(len(ref), len(rest) + 1) for i in same.get(rest[:k], ())}; end = rest if rest.endswith(b'\n') else rest + b')' if x['suite'] == 'commonsense' else None
            if end: k = bisect.bisect_left(keys, end); good |= {order[m][1] for m in range(k, bisect.bisect_left(keys, end + b'\xff' * 8))}
            good = tuple(sorted(good - {q[j]}))
            if good and good not in number: lists.append(good); number[good] = len(lists)
            row.append(number.get(good, 0))
        also.append(row)
    return lists, also


def main():
    suite, model, tok, out = Path(sys.argv[1]), sys.argv[2], load(sys.argv[3]), Path(sys.argv[4]); S = json.loads(suite.read_text(encoding='utf-8')); enc = lambda s: tok.encode(s, add_special_tokens=False).ids; A = alphabet(); n = tok.get_vocab_size(with_added_tokens=True); table = []
    size = {'olmoe': 50304, 'qwen35': 248320, 'qwen4': 248320, 'glimmer': 202048}[model]
    for i in range(size): t = tok.id_to_token(i) if i < n else None; table.append(b'' if t is None else bytes(A[c] for c in t) if all(c in A for c in t) else t.encode())
    b = BOS.get(model, []); pre = {k: b + enc(v) for k, v in S['prefix'].items()}; items, cut = [], 0
    for x in S['items']:
        h, t = x['answer'].rsplit(' The answer is', 1) if x['suite'] == 'reasoning' else ('', x['answer']); t = enc(t); p, q = enc(x['text']), (enc(h + ' The answer is') if h else []) + t; assert B(table[i] for i in p + q).decode() == x['text'] + x['answer'], x['text']      # nothing is lost
        n = MOST.get(x['suite'], 10 ** 9); cut += len(q) > n; items.append([p if x['suite'] in S['prefix'] else b + p, q[:n], len(t)])      # the last number: how many final tokens decide whether the answer is right
    lists, also = equals(table, items, S); d = dict(model=model, suite=hashlib.sha256(suite.read_bytes()).hexdigest(), eos=EOS[model], prefix=pre, items=items, also=also, lists=lists); raw = json.dumps(d, separators=(',', ':')).encode(); out.write_bytes(lzma.compress(raw, preset=6)); print(model, len(table), sum(len(p) + len(q) for p, q, _ in items), 'cut off:', cut, {k: len(v) for k, v in pre.items()}, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest()[:16])


if __name__ == '__main__': main()
