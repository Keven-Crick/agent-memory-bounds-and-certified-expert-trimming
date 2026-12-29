#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Compares the certificates in a Lean file with the router scores of a run. Shares no code with make_lean.py: it reads the Lean source.

  check_cert.py lean=OlmoeOwn.lean scores=scores_olmoe.npz cuts=cuts_olmoe_own.npz [some=1]      some=1: only the texts whose scores are in the file

For every text, layer and position: the eight named experts are different ones and the ones that the engine chose, their scores are not below `low`, the scores of all cut experts stay below `bar` by the
slack, and `bar` is below `low`. If the slack is meant to cover rounding to BF16 (more than 32/1024), the scores are also rounded to BF16, and then every cut expert has to stay below every chosen one. The cut experts are the ones in the file of cuts. All comparisons are exact: a binary32 number times 1024 is a binary64 number, and so are all integers here.
Then it damages one certificate in seven ways, and each of them has to be noticed.
"""
import copy, os, re, sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np


def parse(text):
    numbers = lambda t: [int(v) for v in re.findall(r'\d+', t)]; cuts = {n: [numbers(l) for l in re.findall(r'\[([\d, ]*)\]', v[1:-1])] for n, v in re.findall(r'^def (\w+) : List \(List Nat\) := (\[.*\])$', text, re.M)}
    strip = {n: [[int(h, 16) for h in re.findall(r'0x[0-9a-f]+', l)] for l in v.split('\n')] for n, v in re.findall(r'^def (\w+) : List Strip := \[\n(.*?)\]\n(?=\n)', text, re.S | re.M)}
    for n, k in re.findall(r'^def (\w+) : List Strip := List.replicate (\d+) \[\]$', text, re.M): strip[n] = [[] for _ in range(int(k))]
    E, L = map(int, re.search(r'^theorem all_ok : texts.all \(Text.ok (\d+) (\d+)\) = true := by decide \+kernel$', text, re.M).groups()); how = [int(re.search(r'^def %s : Nat := (\d+)$' % n, text, re.M).group(1)) for n in ('scale', 'offset', 'slack')]
    listed = re.search(r'^def texts : List Text := \[\n(.*?)\]\n', text, re.S | re.M).group(1); T = [(int(t[1:]), cuts[c], int(n), strip[p], int(m), strip[t]) for c, n, p, m, t in re.findall(r'⟨(\w+), (\d+), (\w+), (\d+), (\w+)⟩', listed)]; assert len(T) == listed.count('⟨') and len({t[0] for t in T}) == len(T)
    return T, E, L, how


def bf16(x): u = x.astype(np.float32).view(np.uint32).astype(np.int64); return ((u + 32767 + (u >> 16) % 2) >> 16 << 16).astype(np.uint32).view(np.float32)      # to the nearest number with 8 significant bits, ties to even


def digits(blocks): return np.frombuffer(b''.join(b.to_bytes(640, 'little') for b in blocks), '<u2').reshape(-1, 10).astype(np.int64)


def faults(t, E, L, how, Z, want):
    """number of faults in the certificate of one text, positions times layers, smallest gap between a chosen and a cut expert"""
    i, cuts, n, P, m, S = t; scale, offset, slack = how; at = [int(v) for v in Z['item']].index(i) + int(Z['pre']); p = int(Z['prefix'][at]); st = Z['start']; rows = list(range(st[p], st[p + 1])) if p >= 0 else []; rows += range(st[at], st[at + 1]); bad = int(cuts != [[int(e) for e in np.flatnonzero(c)] for c in want]); least = None
    if n + m != len(rows) or len(P) != L or len(S) != L or len(cuts) != L or Z['router'].shape[1:] != (L, E): return 1 + bad, 0, None
    for l in range(L):
        for part, blocks in ((rows[:n], P[l]), (rows[n:], S[l])):
            if len(part) > 32 * len(blocks) or any(b >> 5120 for b in blocks): bad += 1; continue
            if not part: continue
            D = digits(blocks)[:len(part)]; ids, bar, low = D[:, :8], D[:, 8], D[:, 9]; g = Z['router'][part, l].astype(np.float64) * scale
            if ids.max() >= E: bad += 1; continue
            bad += int((ids[:, 1:] <= ids[:, :-1]).any(1).sum() + (ids != np.sort(Z['route'][part, l].astype(np.int64), 1)).any(1).sum() + (np.take_along_axis(g, ids, 1) < (low - offset)[:, None]).any(1).sum() + (bar >= low).sum())
            if cuts[l]: c = g[:, cuts[l]].max(1); bad += int((c > bar - slack - offset).sum()); r = bf16(Z['router'][part, l]); bad += int((r[:, cuts[l]].max(1) >= np.take_along_axis(r, ids, 1).min(1)).sum()) if slack > 32 else 0; gap = float((np.take_along_axis(g, ids, 1).min(1) - c).min()); least = gap if least is None else min(least, gap)
    return bad, len(rows) * L, least


def check(text, Z, want, some=False, say=print):
    """want(i): the cut that the certificate of text i has to be about. Returns whether everything is right and a summary."""
    T, E, L, how = parse(text); T = [t for t in T if t[0] in set(int(i) for i in Z['item'])] if some else T; R = [faults(t, E, L, how, Z, want(t[0])) for t in T]; bad, n = sum(r[0] for r in R), sum(r[1] for r in R); gaps = [r[2] for r in R if r[2] is not None]; info = dict(texts=len(T), layers_times_positions=n, faults=bad, smallest_gap=min(gaps) / how[0] if gaps else None, slack=how[2] / how[0])
    say(info); t = T[0]; l = next(q for q, c in enumerate(t[1]) if c); j = 3 if t[2] else 5; noticed = []; w = want(t[0])      # j: where the first position of the text has its certificate

    def damage(name, change, Z1=None): x = list(copy.deepcopy(t)); change(x); f = faults(x, E, L, how, Z1 or Z, w)[0]; noticed.append(f > 0); say('noticed' if f else 'MISSED ', name)
    def add(q, v): return lambda x: x[j][l].__setitem__(0, x[j][l][0] + (v << 16 * q))
    damage('another expert is named', lambda x: x[j][l].__setitem__(0, x[j][l][0] ^ 1)); damage('the limit for the chosen experts is too high by one unit', add(9, 1)); damage('the limit for the cut experts is too low by one unit', add(8, -1))
    damage('a cut expert is missing in the list', lambda x: x[1][l].pop()); damage('a layer is missing', lambda x: x[5].pop()); damage('the text is one token longer', lambda x: x.__setitem__(4, x[4] + 1)); r = Z['router'].copy(); at = [int(v) for v in Z['item']].index(t[0]) + int(Z['pre']); p = int(Z['prefix'][at]); b = int(Z['start'][p if t[2] or p >= 0 else at]); r[b, l, t[1][l][0]] = r[b, l].max(); damage('a cut expert is chosen after all', lambda x: None, dict(Z, router=r))
    info['damages_noticed'] = '%d/%d' % (sum(noticed), len(noticed)); return bad == 0 and n > 0 and all(noticed), info


def main():
    a = dict(x.split('=', 1) for x in sys.argv[1:]); Z = dict(np.load(a['scores'])); C = np.load(a['cuts']); L, E = Z['router'].shape[1:]; names = [str(n) for n in C['names']]; want = lambda i: np.unpackbits(C['cut.own-%d' % i if 'own-%d' % i in names else 'cut.agent'])[:L * E].reshape(L, E); ok, _ = check(open(a['lean'], encoding='utf-8').read(), Z, want, a.get('some') == '1'); return not ok


if __name__ == '__main__': sys.exit(main())
