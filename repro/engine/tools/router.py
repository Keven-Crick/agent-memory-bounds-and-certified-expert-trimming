#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""What does a router do that calculates in BF16? From router scores recorded in binary32, without a model.

  router.py scores=scores_qwen4.npz cuts=cuts_qwen4_own.npz [out=router.json]

ties      A router in BF16 knows its scores to 8 significant bits. How often are the 8th and the 9th expert level then? Which of the two is chosen depends on how a library breaks ties.
weights   The weights of the chosen experts are a softmax. If it runs over all experts and is divided by the sum over the chosen ones afterwards, the other experts cancel in exact arithmetic only. In how
          many choices do all 8 weights keep their bits when the rows of experts that the text never chooses are taken out of the router? The scores are rounded to BF16 first, as such a router does. Then
          three ways to go on: `binary32`: softmax and division in binary32; `binary32, then BF16`: the same, and the weights rounded to BF16 at the end; `BF16`: rounded after the softmax, after the sum over
          the 8 and after the division. If the softmax runs over the 8 chosen experts only, the other rows do not enter at all.

All of this consists of IEEE additions, multiplications, divisions and conversions in a fixed order, the exponential too, so both architectures count the same.
"""
import json, os, sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np

WAYS = ('binary32', 'binary32, then BF16', 'BF16'); ROWS = 512      # tokens at a time


def bf16(x): u = np.ascontiguousarray(x, np.float32).view(np.uint32); return ((u + np.uint32(0x7fff) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xffff0000)).view(np.float32)      # to the nearest number with 8 significant bits, ties to even


def exp64(x):
    """exponential for x <= 0, error below 1e-15"""
    k = np.rint(x * 1.4426950408889634); r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10; p = np.full_like(r, 1 / 6227020800)
    for n in (479001600, 39916800, 3628800, 362880, 40320, 5040, 720, 120, 24, 6, 2, 1, 1): p = p * r + 1 / n
    return np.ldexp(p, k.astype(np.int32))


def total(p):
    t = p[..., 0]
    for j in range(1, p.shape[-1]): t = t + p[..., j]
    return t


def ties(g, k=8):
    """g: tokens x layers x experts"""
    T, L, _ = g.shape; layer = np.zeros((2, L), np.int64); token = np.zeros(2, np.int64); low, high = np.inf, -np.inf
    for b in range(0, T, ROWS):
        x = g[b:b + ROWS]
        for q, y in enumerate((x, bf16(x))): s = -np.partition(-y, (k - 1, k), 2)[:, :, k - 1:k + 1]; hit = s[:, :, 0] == s[:, :, 1]; layer[q] += hit.sum(0); token[q] += int(hit.any(1).sum()); low, high = min(low, float(s[:, :, 0].min())), max(high, float(s[:, :, 0].max()))
    return dict(tokens=T, choices=T * L, level_in_binary32=int(layer[0].sum()), level_in_BF16=int(layer[1].sum()), tokens_with_a_tie_in_BF16=int(token[1]), by_layer_in_BF16=layer[1].tolist(), last_chosen_score=[round(low, 3), round(high, 3)])


def weights(g, cut, rows=None, k=8):
    """cut: layers x experts, 1 for the rows that are taken out; none of these experts may be chosen"""
    rows = np.arange(len(g)) if rows is None else np.asarray(rows); L, E = cut.shape; lay = np.arange(L)[None, :, None]; out = dict(choices=len(rows) * L, **dict.fromkeys(WAYS, 0))
    for b in range(0, len(rows), ROWS):
        y = bf16(g[rows[b:b + ROWS]]); order = np.argsort(-y, 2, kind='stable')[:, :, :k]; assert not cut[lay, order].any(), 'a cut expert is chosen'; e = exp64(y.astype(np.float64) - y.max(2, keepdims=True)).astype(np.float32); top = np.take_along_axis(e, order, 2); got = []
        for keep in (np.ones_like(cut), 1 - cut):
            s = np.zeros(e.shape[:2], np.float32); f = keep.astype(np.float32)
            for j in range(E): s = s + e[:, :, j] * f[:, j]
            p = top / s[..., None]; w = p / total(p)[..., None]; q = bf16(p); got.append((w, bf16(w), bf16(q / bf16(total(q))[..., None])))
        for n, u, v in zip(WAYS, *got): out[n] += int((u == v).all(2).sum())
    return out


def add(a, b): return {n: a[n] + b[n] for n in a} if a else dict(b)


def recorded(Z, C):
    """the texts of a file of scores, each with the cut that was made for it"""
    L, E = Z['router'].shape[1:]; w = {}
    for j, i in enumerate(Z['item']): q = int(Z['pre']) + j; p = int(Z['prefix'][q]); rows = np.r_[np.arange(Z['start'][p], Z['start'][p + 1]) if p >= 0 else np.arange(0), np.arange(Z['start'][q], Z['start'][q + 1])]; w = add(w, weights(Z['router'], np.unpackbits(C['cut.own-%d' % i])[:L * E].reshape(L, E), rows))
    return dict(texts=[int(i) for i in Z['item']], ties=ties(Z['router']), weights=w)


def main():
    a = dict(x.split('=', 1) for x in sys.argv[1:]); r = recorded(dict(np.load(a['scores'])), np.load(a['cuts'])); print(json.dumps(r))
    if 'out' in a: open(a['out'], 'w').write(json.dumps(r, indent=1) + '\n')


if __name__ == '__main__': main()
