#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Puts the parts of stage=base into one file: merge_base.py model=NAME out=base_NAME.npz part0.npz part1.npz ...

A part written as 0:FILE is used without its look-ups, because they were read again in a run of their own. Keeps which answers are right (judged from the recorded first choices), the use of all units (added up, binary32) and the experts chosen for every token of every text. probe.py stage=choose and tools/report.py read this file.
"""
import os, sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import probe


def part(f, model):
    b = dict(np.load(f[2:] if f.startswith('0:') else f)); g = 2 * probe.SUITES.index('lookup')
    if f.startswith('0:'):
        assert probe.groups(model)[1] > 6, 'look-ups are not counted apart'; b = {k: v for k, v in b.items() if not k.startswith('1.')}
        for k in ('use.mass', 'use.norm', 'use.count', 'use.gap'): b[k][g:g + 2] = np.inf if k == 'use.gap' else 0
    return b


def main():
    a = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x); out = a['out']; B = [part(f, a['model']) for f in sys.argv[1:] if '=' not in f]; I, K = probe.load(a['model']); r = {}
    for k in ('use.mass', 'use.norm', 'use.count'):
        if k in B[0]: r[k] = sum(b[k].astype(np.float64) for b in B).astype(np.float32)
    if 'use.gap' in B[0]: r['use.gap'] = np.min([b['use.gap'] for b in B], 0)
    if probe.groups(a['model'])[1] == 6:      # all agent work is one group here. The use by look-ups can be told apart where a run has read no other agent work of that half; elsewhere it stays unknown (NaN)
        look = np.zeros((2, *B[0]['use.mass'].shape[1:]))
        for b in B:
            kinds = {(I[int(i)]['split'], I[int(i)]['suite'] == 'lookup') for p in '01' if p + '.item' in b for i in b[p + '.item'] if I[int(i)]['suite'] in probe.CORE}
            for sp in (0, 1): look[sp] += (np.nan if (sp, False) in kinds else b['use.mass'][2 + sp]) if (sp, True) in kinds else 0
        r['use.look'] = look.astype(np.float32)
    if 'len' in B[0]: assert all((b['len'] == B[0]['len']).all() for b in B); r['len'] = B[0]['len']
    for p in '01':
        P = [b for b in B if p + '.item' in b]
        if not P: continue
        item = np.concatenate([b[p + '.item'] for b in P]); o = np.argsort(item, kind='stable'); assert len(set(item.tolist())) == len(item); r[p + '.item'] = item[o].astype(np.int32); r[p + '.right'] = np.concatenate([probe.recorded(I, K, b, p)[1] for b in P])[o]
        at = [np.searchsorted(b[p + '.text'], np.arange(len(b[p + '.item']) + 1)) for b in P]; nll = [b[p + '.nll'] for b in P]; r[p + '.mark'] = np.array([probe.mark(x[a[j]:a[j + 1]]) for x, a in zip(nll, at) for j in range(len(a) - 1)], np.uint64)[o]
        T = [(b, int(b[p + '.pre']) + j) for b in P for j in range(len(b[p + '.item']))]; n = [int(b[p + '.start'][s + 1] - b[p + '.start'][s]) for b, s in T]; r[p + '.start'] = np.cumsum([0] + [n[i] for i in o]).astype(np.int64); r[p + '.pre'] = np.array(0)
        if p + '.route' in P[0]: C = {id(b): b[p + '.route'] for b in P}; r[p + '.route'] = np.concatenate([C[id(T[i][0])][T[i][0][p + '.start'][T[i][1]]:T[i][0][p + '.start'][T[i][1] + 1]] for i in o])
    np.savez_compressed(out, **r); print(out, {k: v.shape for k, v in r.items()}, os.path.getsize(out))


if __name__ == '__main__': main()
