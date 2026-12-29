#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Takes the removal costs of the experts of Qwen4-35B-A3B out of the statistics that MouseWurX published (Apache-2.0), for the table "the same experts in other data" of tools/report.py.

  other_data.py removal=expert_removal.csv texts=expert_cost_by_text.csv out=other_qwen4.npz

Source: huggingface.co/datasets/MouseWurX/Qwen4-35B-A3B-Expert-and-Quantization-Statistics, commit 5e9fbfc6da29fa496932a4aff24df9fad2d4248b. For each expert it estimates from the curvature of the loss what taking it out costs
(KL divergence), on 393,216 tokens of 31 kinds of text read by a variant of the model ("Uncensored"). Nothing of this was used to choose the cuts. Written here: the cost of each expert on each kind of text, added up over
its three matrices, and how many tokens chose it.
"""
import csv, hashlib, sys
import numpy as np

SHA = dict(removal='8431bd1ab8b575760cc9fc849a6eed5b1ac2455e55373d54b6cf70e6103a67af', texts='c1ce674971dff0b13205ccd5ae6331bbff51e0c520748b57863659a84764da12')


def main():
    a = dict(x.split('=', 1) for x in sys.argv[1:]); L, E = 40, 256
    for k, h in SHA.items(): assert hashlib.sha256(open(a[k], 'rb').read()).hexdigest() == h, 'another version of ' + k
    total = {(r['tensor'], r['expert']): float(r['est_kld_removed']) for r in csv.DictReader(open(a['removal']))}; words = np.zeros((L, E), np.int64)
    for r in csv.DictReader(open(a['removal'])): words[int(r['layer']), int(r['expert'])] = int(float(r['words_routed']))
    f = csv.reader(open(a['texts'])); kinds = next(f)[3:]; cost = np.zeros((L, E, len(kinds)))
    for r in f: cost[int(r[1]), int(r[2])] += total[r[0], r[2]] * np.array([float(x) for x in r[3:]])
    np.savez_compressed(a['out'], kinds=np.array(kinds), cost=cost.astype(np.float32), words=words, sha256=np.array([SHA['removal'], SHA['texts']])); print(len(kinds), 'kinds of text;', int((words == 0).sum()), 'experts never chosen in', int(words[0].sum() // 8), 'tokens')


if __name__ == '__main__': main()
