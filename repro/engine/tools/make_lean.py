#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Writes the data modules of the Lean part.

  probe.py stage=certify calls certificates(): certificates that no cut expert is chosen anywhere in a text
  make_lean.py bank model=NAME bases=base.npz out=OlmoeUse.lean     use of all units on the judged texts, and what every choice of them costs

A certificate has ten numbers for each layer and position: the 8 chosen experts in increasing order, `bar` and `low`. Scores are stored as integers below 2^15, 1024 for one unit of the router plus
16384. `low` is the worst score of a chosen expert, rounded down; `bar` is the best score of a cut expert, rounded up, plus the slack. A slack of 14 covers machines whose router scores are off by up to
7/1024. Qwen4 has a slack of 46: it also covers a router that rounds these scores to BF16 at the end, which moves a number below 8 by up to 16/1024 (Lean: Text.exact_rounded). For that both limits have to
lie between -8 and 8, so `bar` is raised to FLOOR where all cut experts are far away. The last block of 32 positions is filled up with copies of the last position. All of this is exact, because a binary32 number times 1024 is a binary64 number.
Shares of use are stored in units of 2^-30 of a layer's output, rounded down.
"""
import os, sys
from fractions import Fraction
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(HERE))
SCALE, OFFSET, SLACK, FLOOR, CEILING, BLOCK = 1024, 16384, dict(olmoe=14, qwen4=46), 8231, 24584, 32
HEAD = '-- Copyright (c) 2026 Keven Crick\n-- SPDX-License-Identifier: Apache-2.0\n-- Written by tools/make_lean.py.\n'
NAME = dict(olmoe='Olmoe', qwen4='Qwen4', qwen35='Qwen35', glimmer='Glimmer')


def own_cut(g, margin):
    """all experts that stay behind the eighth best one by more than the margin at every position; g: positions x layers x experts"""
    return ((np.sort(g, 2)[:, :, -8, None] - g).min(0) > margin).astype(np.uint8)


def strips(g, cut, slack):
    """the blocks of every layer, or None if a cut expert comes too close"""
    T, L, E = g.shape; out = []
    for l in range(L):
        s = g[:, l].astype(np.float64) * SCALE; order = np.argsort(-s, 1, kind='stable')[:, :8]; low = np.floor(np.take_along_axis(s, order, 1).min(1)).astype(np.int64) + OFFSET; c = np.flatnonzero(cut[l])
        bar = np.ceil(s[:, c].max(1)).astype(np.int64) + OFFSET + slack if len(c) else np.zeros(T, np.int64)
        if slack > 32: bar = np.maximum(bar, FLOOR); assert low.max() < CEILING, 'a limit for BF16'
        assert low.min() > 0 and max(low.max(), bar.max()) < 32768 and bar.min() >= 0, 'range of 15 bits'
        if (bar >= low).any(): return None
        rows = np.concatenate([np.sort(order, 1), bar[:, None], low[:, None]], 1).astype('<u2'); rows = np.concatenate([rows, np.repeat(rows[-1:], -T % BLOCK, 0)]); out.append([int.from_bytes(rows[b:b + BLOCK].tobytes(), 'little') for b in range(0, len(rows), BLOCK)])
    return out


def certificates(model, arm, cut, Z, items, I):
    """cut: layers x experts, or for each item its own one. Texts under a common cut share the certificate of their prefix. Returns the module and a table."""
    g, start, pre = Z['router'], Z['start'], Z['pre']; L, E = g.shape[1:]; at = {int(i): j for j, i in enumerate(Z['item'])}; span = lambda q: np.arange(start[q], start[q + 1]); common = not isinstance(cut, dict); show = lambda c: '[%s]' % ', '.join(str([int(e) for e in np.flatnonzero(r)]) for r in c)
    lean = lambda name, x: 'def %s : List Strip := [\n%s]\n' % (name, ',\n'.join('  [' + ', '.join(hex(b) for b in l) + ']' for l in x)); body, texts, table, done, left = [], [], [], {}, []; module = NAME[model] + arm.capitalize(); slack = SLACK[model]
    if common: body.append('/-- The cut experts of each layer. -/\ndef cuts : List (List Nat) := %s\n' % show(cut))
    else: body.append('/-- These certificates cover prefix and text together. -/\ndef noPrefix : List Strip := List.replicate %d []\n' % L)
    for i in items:
        j = at[i]; p = int(Z['prefix'][pre + j]); own = span(pre + j); head = span(p) if p >= 0 else own[:0]; kind = I[i]['suite']
        if common:
            if kind not in done:
                x = strips(g[head], cut, slack) if len(head) else [[] for _ in range(L)]; done[kind] = x is not None
                if x is not None: body.append('/-- The prefix of the texts of the kind %s, %d tokens. -/\n' % (kind, len(head)) + lean('p_' + kind, x))
            x = strips(g[own], cut, slack) if done[kind] else None
            if x is None: left.append(i); continue
            body.append('/-- %s, text %d of the suite, %d tokens. -/\n' % (kind, i, len(own)) + lean('t%d' % i, x)); texts.append('⟨cuts, %d, p_%s, %d, t%d⟩' % (len(head), kind, len(own), i)); table.append(dict(item=i, kind=kind, tokens=len(head) + len(own), experts_cut=int(cut.sum())))
        else:
            rows = np.r_[head, own]; x = strips(g[rows], cut[i], slack)
            if x is None: left.append(i); continue
            body.append('/-- The experts that are cut for text %d. -/\ndef c%d : List (List Nat) := %s\n\n/-- %s, text %d of the suite, %d tokens with its prefix, %d experts cut. -/\n' % (i, i, show(cut[i]), kind, i, len(rows), cut[i].sum()) + lean('t%d' % i, x)); texts.append('⟨c%d, 0, noPrefix, %d, t%d⟩' % (i, len(rows), i)); table.append(dict(item=i, kind=kind, tokens=len(rows), experts_cut=int(cut[i].sum())))
    what = '%d texts under one cut of %d experts' % (len(texts), cut.sum()) if common else '%d texts, each with a cut of its own' % len(texts)
    text = HEAD + 'import MsrProbe.Strip\n\n/-! Certificates for %s, a network of %d layers with %d experts each: %s. -/\n\nnamespace MsrProbe.%s\n\n' % (model, L, E, what, module) + '\n'.join(body)
    text += '\n/-- How scores were turned into integers. -/\ndef scale : Nat := %d\ndef offset : Nat := %d\ndef slack : Nat := %d\n\n/-- All certificates: cut experts, tokens and certificate of the prefix, tokens and certificate of the text. -/\ndef texts : List Text := [\n  %s]\n\n/-- **No cut expert is chosen in any of these texts.** What this means for the network is `Text.exact`. -/\ntheorem all_ok : texts.all (Text.ok %d %d) = true := by decide +kernel\n%s\nend MsrProbe.%s\n' % (SCALE, OFFSET, slack, ',\n  '.join(texts), E, L, '\n/-- All limits lie between -8 and 8, where a step of BF16 is at most 1/32. With that these certificates also hold for a router that rounds its scores to BF16 (`Text.exact_rounded`). -/\ntheorem in_range : texts.all Text.inRange = true := by decide +kernel\n' if slack > 32 else '', module)
    return text, table, left


def write_bank(a):
    import probe
    U = probe.Use(a['model'], a['bases'].split(',')); t, c = shares(U); n = NAME[a['model']] + 'Use'; pad = -len(t) % 64; t, c = np.r_[t, np.zeros(pad, np.int64)], np.r_[c, np.zeros(pad, np.int64)]; assert max(t.max(), c.max()) < 2 ** 32
    pairs = np.stack([t, c], 1).astype('<u4'); zs = [int.from_bytes(pairs[b:b + 64].tobytes(), 'little') for b in range(0, len(t), 64)]; T, C = int(t.sum()), int(c.sum())
    small = U.L * U.U < 20000      # the kernel needs about 10 seconds for each statement about 100,000 units
    out = limits(t, c, (4, 2) if small else (2,))      # a quarter and a half of the trivia output
    text = HEAD + 'import MsrProbe.Choice\n\n/-! What each of the %d units of %s produces on the trivia questions and on the core texts of split 1, in units of 2^-30 of the output of\na layer. The totals are %d for the trivia questions and %d for the core texts. -/\n\nnamespace MsrProbe.%s\n\nset_option maxRecDepth 100000 in\ndef data : List (List Nat) := [\n%s]\n' % (U.L * U.U, a['model'], T, C, n, ',\n'.join('  [' + ', '.join(map(hex, zs[b:b + 48])) + ']' for b in range(0, len(zs), 48)))
    for part, p, q, g, tau, least, pct in out: text += '\n/-- Whoever cuts units that produce at least 1/%d of the trivia output cuts units that produce at least %.2f percent of the core output. -/\ntheorem floor_%d (S : Nat → Bool) (h : %d ≤ taken S (·.1) 0 (bank data)) : %d ≤ taken S (·.2) 0 (bank data) := by\n  have h1 := floor_of_gain (p := %d) (q := %d) (g := %d) (by decide +kernel) S h\n  omega\n' % (part, pct, part, tau, least, p, q, g)
    text += ('\n/-- The total of the trivia questions. -/\ntheorem total : gainAll 0 1 data = %d := by decide +kernel\n' % T if small else '') + '\nend MsrProbe.%s\n' % n; Path(a['out']).write_text(text); print(a['model'], 'units', len(t) - pad, 'trivia', T, 'core', C, [(x[0], round(x[-1], 3)) for x in out], 'bytes', len(text))


def shares(U): return [np.floor(x * 2 ** 30).astype(np.int64).ravel() for x in (U.share('trivia', 1), U.core(1))]


def limits(t, c, parts):
    """Lean, Choice: no set of units has q T > p C + gain, with gain the sum of the positive q t - p c. So a set with at least the given part of the trivia output takes at least `least` of the core output. All integers."""
    T, C = int(t.sum()), int(c.sum()); order = np.argsort(-(t / np.maximum(c, 1)), kind='stable'); ct = np.cumsum(t[order]); out = []
    for part in parts: i = int(np.searchsorted(ct, T / part)); lam = Fraction(int(t[order[i]]), max(1, int(c[order[i]]))).limit_denominator(1000); p, q = lam.numerator, lam.denominator; g = int(np.maximum(q * t - p * c, 0).sum()); tau = T // part; least = (q * tau - g + p - 1) // p; out.append((part, p, q, g, tau, least, 100 * least / C))
    return out


if __name__ == '__main__': dict(bank=write_bank)[sys.argv[1]](dict(x.split('=', 1) for x in sys.argv[2:]))
