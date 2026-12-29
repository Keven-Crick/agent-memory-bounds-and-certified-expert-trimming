#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Do two runs give the same bits for the texts and networks that they have in common? The runs may come from different machines and may have read the texts in other company.

  compare_isa.py A.npz B.npz...      A and B: arms.npz of stage=arms of one model

For every text and every network in A that some B has as well: first choice, likelihood of the reference token, probability and lead of the first choice, divergence from the whole model, all compared as bits.
"""
import sys
import numpy as np


def parts(z):
    """for each text its judged places and its rows"""
    at = np.searchsorted(z['text'], np.arange(len(z['item']) + 1)); s, p = z['start'], int(z['pre']); return {int(i): (slice(at[j], at[j + 1]), slice(s[p + j], s[p + j + 1])) for j, i in enumerate(z['item'])}


def compare(a, others):
    n = same = places = 0; A = parts(a)
    for b in others:
        B = parts(b)
        for m in ['-', *map(str, a['names'])]:
            for i in A:
                if i not in B or m + '.top' not in b: continue
                ok = True
                for k, rows in (('top', 0), ('nll', 0), ('p', 0), ('lead', 0), ('kl', 0), ('same', 1), ('mass', 1)):
                    f = '%s.%s' % (m, k)
                    if f in a and f in b: ok &= a[f][A[i][rows]].tobytes() == b[f][B[i][rows]].tobytes()
                n += 1; same += ok; places += A[i][0].stop - A[i][0].start
    return n, same, places


if __name__ == '__main__': n, same, places = compare(np.load(sys.argv[1]), [np.load(f) for f in sys.argv[2:]]); print('%d of %d pairs of text and network have the same bits (%d judged places)' % (same, n, places)); sys.exit(not n or same != n)
