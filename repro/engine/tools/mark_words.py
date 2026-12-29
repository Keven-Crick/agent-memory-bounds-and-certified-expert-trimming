#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Which tokens of a question are the name that it asks about? Marks all tokens of the kinds trivia and lookup, for the table "where are the cut experts used" of tools/report.py.

  mark_words.py model=qwen4 tokenizer=tokenizer.json out=words_qwen4.npz

Marks: 0 the name asked about, 1 the other words from "Question:" to "Answer:", 2 the answer, 3 the search result in front of a look-up. A token that begins with the space before the name belongs to the name.
"""
import json, os, re, sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import probe

FORMS = [re.compile(f) for f in (r"What is (.+)'s occupation\?", r'In what city was (.+) born\?', r'What genre is (.+)\?', r'Who is the (?:father|mother|author) of (.+)\?', r'In what country is (.+)\?', r'Who was the (?:producer|director|composer) of (.+)\?', r'What is (.+) the capital of\?', r'Who was the screenwriter for (.+)\?',
                                 r'What color is (.+)\?', r'What is the (?:religion|capital) of (.+)\?', r'What sport does (.+) play\?')]


def letters(path):
    """the bytes of every token"""
    t = json.loads(Path(path).read_text(encoding='utf-8')); b = [*range(33, 127), *range(161, 173), *range(174, 256)]; more = [x for x in range(256) if x not in b]; back = {chr(q): p for p, q in zip(b + more, b + [256 + i for i in range(len(more))])}
    V = {i: b''.join(bytes([back[c]]) if c in back else c.encode() for c in k) for k, i in t['model']['vocab'].items()}; V.update({x['id']: x['content'].encode() for x in t.get('added_tokens', [])}); return V


def main():
    a = dict(x.split('=', 1) for x in sys.argv[1:]); I, K = probe.load(a['model']); V = letters(a['tokenizer']); item, start, kind = [], [0], []; count = lambda s: len(s.encode())
    for i, x in enumerate(I):
        if x['suite'] not in ('trivia', 'lookup'): continue
        ids = K['items'][i][0] + K['items'][i][1]; text = b''.join(V[t] for t in ids).decode(); q = text.index('Question: '); g = [m for m in (f.match(text[q + 10:]) for f in FORMS) if m]; assert len(g) == 1, text
        begin, lo, hi, end = count(text[:q]), count(text[:q + 10 + g[0].start(1)]), count(text[:q + 10 + g[0].end(1)]), count(text[:text.index('Answer:') + 7]); at = 0
        for t in ids: b, at = at, at + len(V[t]); kind.append(3 if (b + at) / 2 < begin else 0 if lo - 1 <= b and at <= hi else 1 if at <= end else 2)
        item.append(i); start.append(len(kind))
    np.savez_compressed(a['out'], item=np.array(item, np.int32), start=np.array(start, np.int64), kind=np.array(kind, np.uint8)); print(a['model'], len(item), 'texts', dict(zip(('name', 'question', 'answer', 'result'), np.bincount(kind, minlength=4).tolist())))


if __name__ == '__main__': main()
