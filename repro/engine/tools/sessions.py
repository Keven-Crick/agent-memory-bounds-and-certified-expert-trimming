#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""How long does a mixture stay exact when its least used experts are cut, and how many experts must be loaded when all are kept but only some fit into memory? From recorded choices of experts, without a model.

  sessions.py routes=routes_qwen4.npz [cuts=cuts_qwen4.npz] [leads=leads_qwen4.npz] out=sessions.json [--check]

The file holds the 8 experts that Qwen4-35B-A3B chose for each token in each of its 40 layers, in 10 sessions of an agent (16,573 tokens, 8 tasks) and 32 chat replies. For each agent session the least used
experts are chosen on the sessions of all other tasks and the chats. The session stays exact up to its first token that would have used one of them (Lean: Moe.run_prefix).
With cuts= the cuts that were chosen on the short texts of the benchmark are tried on these sessions as well. With leads= (how far every expert stays behind the chosen ones in each tool call, plan and look-up of the
benchmark, in 1024ths) cuts with a wide safety distance are tried: experts that stay behind by at least this distance in all of these texts.
"""
import json, os, sys
from collections import OrderedDict
from heapq import heappop, heappush
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np

L, E = 40, 256; TASK = {2: 'T09', 3: 'T10', 4: 'T06', 5: 'T03', 6: 'T03', 7: 'T02', 8: 'T02', 9: 'T12', 10: 'T08', 11: 'T05'}; CHAT = range(12, 44)


def unused(texts, L, E, marks):
    """experts that none of the first n tokens has used, for each n in marks; texts: the chosen experts, tokens x layers x 8, one after the other"""
    a = np.concatenate(texts); n = len(a); k = (np.arange(L)[None, :, None] * E + a).reshape(n, -1); first = np.full(L * E, n); first[k[::-1].ravel()] = np.repeat(np.arange(n)[::-1], k.shape[1]); return [int((first >= m).sum()) for m in marks]      # last token first: the first use is written last


def curve(orders, L, E):
    """median over several orders of the texts"""
    T = sum(map(len, orders[0])); marks = [n for n in (10, 30, 100, 300, 1000, 3000, 10000, 30000) if n < T] + [T]; return [[n, float(k)] for n, k in zip(marks, np.median([unused(o, L, E, marks) for o in orders], 0))]


def uses(a):
    """index of the first and of the second token of a text that uses each expert"""
    T = len(a); k = (np.arange(L)[None, :, None] * E + a).reshape(T, -1); t = np.repeat(np.arange(T), k.shape[1]); k = k.ravel(); s = np.argsort(k, kind='stable'); k, t = k[s], np.r_[t[s], [0, 0]]; at, stop = np.searchsorted(k, np.arange(L * E)), np.searchsorted(k, np.arange(L * E), 'right'); never = 10 ** 9; return np.where(stop > at, t[at], never), np.where(stop > at + 1, t[at + 1], never)


def waits(texts, seed, orders):
    """How long does a cut last that takes all experts not used so far? Texts in random order; after about n tokens, at the end of a text, count the experts that exactly one token has used. Good's estimate for the
    chance that the next token needs a new expert is that count divided by n, so the mean wait should be n divided by the count. Compared with the wait until a cut expert is needed."""
    rng = np.random.default_rng(seed); U = [uses(a) for a in texts]; size = np.array([len(a) for a in texts]); T = int(size.sum()); out = {}
    for _ in range(orders):
        o = rng.permutation(len(texts)); end = np.cumsum(size[o]); first, second = np.partition(np.concatenate([[U[i][0] + e - size[i], U[i][1] + e - size[i]] for i, e in zip(o, end)]), 1, 0)[:2]
        for n0 in (2000, 5000, 10000):
            n = int(end[np.searchsorted(end, n0)]); later = first[first >= n]
            if n < T - 200 and later.min() < T: once = int(((first < n) & (second >= n)).sum()); out.setdefault(n0, []).append((n, once, len(later), n / max(1, once), int(later.min()) - n))
    rows = []
    for v in out.values(): v = np.array(v, float); m = v.mean(0); q = np.median(v, 0); rows.append(dict(tokens_watched=q[0], experts_seen_once=q[1], experts_cut=q[2], predicted_mean_wait=round(m[3], 1), observed_mean_wait=round(m[4], 1), predicted_median_wait=round(m[3] * float(np.log(2)), 1), observed_median_wait=q[4], orders=len(v)))
    return rows


def touch(route, cut):
    """tokens before the first one that uses a cut expert, and the number of tokens that use one"""
    hit = cut[np.arange(L)[None, :, None], route].any((1, 2)); at = np.flatnonzero(hit); return int(at[0]) if len(at) else len(route), int(hit.sum())


def residency(route, count, room):
    """Loads per token when all experts are kept but only `room` of them fit into memory, tokens one by one, all sessions in a row, whatever is in memory at the start (the first `room` loads are not counted).
    Three rules: replace the expert that was used least recently; the fewest loads that any rule can reach, because it knows the future (Belady 1966: replace the expert that is needed last); and a fixed set, the most
    used experts of all other tasks and the chats, where every other expert is loaded for one use."""
    q = (np.arange(L)[None, :, None] * E + np.sort(np.concatenate([route[k] for k in TASK]), 2)).ravel(); T = len(q) // (L * 8); o = np.argsort(q, kind='stable'); same = q[o][1:] == q[o][:-1]; following = np.full(len(q), len(q)); following[o[:-1][same]] = o[1:][same]; memory = OrderedDict(); lru = best = held = fixed = 0; due = [-1] * (L * E); heap = []
    for x, n in zip(q.tolist(), following.tolist()):
        if x in memory: memory.move_to_end(x)
        else:
            lru += 1; memory[x] = 1
            if len(memory) > room: memory.popitem(False)
        if due[x] < 0:
            best += 1; held += 1
            while held > room:
                n_, y = divmod(-heappop(heap), L * E)
                if due[y] == n_: due[y] = -1; held -= 1      # entries of an expert that was used again since are outdated
        due[x] = n; heappush(heap, -(n * L * E + x))
    for k in TASK: seen = (sum(count[j] for j in TASK if TASK[j] != TASK[k]) + sum(count[j] for j in CHAT)).ravel(); fixed += int(count[k].ravel()[np.argsort(-seen, kind='stable')[room:]].sum())
    return dict(room_percent=round(100 * room / L / E, 1), any_rule_at_least=round((best - room) / T, 2), least_recently_used=round((lru - room) / T, 2), fixed_set=round(fixed / T, 2))


def analyse(path, cuts, leads=None):
    z = np.load(path); route = {int(k.split('.')[1]): z[k] for k in z.files}; count = {k: np.stack([np.bincount(r[:, l].ravel(), minlength=E) for l in range(L)]) for k, r in route.items()}; rng = np.random.default_rng(0); T = sum(len(route[k]) for k in TASK); rows = []
    for percent in (1, 2, 5, 10, 20, 30, 50):
        n = int(round(percent / 100 * L * E)); v = dict(exact=[], touched=[], random_exact=[], random_touched=[], use=[])
        for k in TASK:
            seen = sum(count[j] for j in TASK if TASK[j] != TASK[k]) + sum(count[j] for j in CHAT); cut = np.zeros(L * E, bool); cut[np.argsort(seen.ravel() + rng.random(L * E) * 0.5, kind='stable')[:n]] = True; cut = cut.reshape(L, E); a, b = touch(route[k], cut); v['exact'].append(a); v['touched'].append(b); v['use'].append(int(count[k][cut].sum()))
            r = np.zeros(L * E, bool); r[rng.choice(L * E, n, replace=False)] = True; a, b = touch(route[k], r.reshape(L, E)); v['random_exact'].append(a); v['random_touched'].append(b)
        rows.append(dict(cut_percent=percent, median_exact_tokens=float(np.median(v['exact'])), tokens_before_the_first_touch=sum(v['exact']), tokens_that_touch_a_cut_expert=sum(v['touched']), part_of_all_choices=round(sum(v['use']) / (T * L * 8), 6), random_cut=dict(median_exact_tokens=float(np.median(v['random_exact'])), tokens_that_touch=sum(v['random_touched'])), sessions=dict(zip(map(str, TASK), v['exact']))))
    used = sum(count[k] for k in TASK) > 0; both = used | (sum(count[k] for k in CHAT) > 0); S = [route[k] for k in TASK]; grow = curve([S[i:] + S[:i] for i in range(len(S))], L, E)      # each session once as the first one
    more = {}
    if cuts:
        C = np.load(cuts)
        for name in [str(n) for n in C['names']]: cut = np.unpackbits(C['cut.' + name])[:L * E].reshape(L, E) > 0; v = [touch(route[k], cut) for k in TASK]; more[name] = dict(experts_cut=int(cut.sum()), median_exact_tokens=float(np.median([x[0] for x in v])), tokens_that_touch_a_cut_expert=sum(x[1] for x in v), part_of_all_choices=round(sum(int(count[k][cut].sum()) for k in TASK) / (T * L * 8), 6))
    far = []
    if leads:
        lead = np.load(leads)['lead'].astype(np.int32).min(0)
        for d in (256, 512, 768, 1024): cut = lead >= d; v = [touch(route[k], cut) for k in TASK]; far.append(dict(distance=d / 1024, experts_cut=int(cut.sum()), median_exact_tokens=float(np.median([x[0] for x in v])), tokens_that_touch_a_cut_expert=sum(x[1] for x in v), sessions_without_a_touch=sum(x[1] == 0 for x in v)))
    return dict(experts=L * E, agent_tokens=T, unused_by_the_agent=int((~used).sum()), unused_by_agent_and_chats=int((~both).sum()), unused_after_tokens=grow, held_out_sessions=rows, waits=dict(agent_sessions=waits(S, 1, 200), chat_replies=waits([route[k] for k in CHAT], 2, 200)), loads_per_token=[residency(route, count, int(f * L * E)) for f in (.25, .5, .6, .8, .9)], cuts_of_the_benchmark=more, cuts_with_a_distance=far)


def main():
    a = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x); t = json.dumps(analyse(a['routes'], a.get('cuts'), a.get('leads')), indent=1) + '\n'
    if '--check' in sys.argv: ok = Path(a['out']).read_text(encoding='utf-8') == t; print('sessions', 'reproduced' if ok else 'DIFFER'); return not ok
    Path(a['out']).write_text(t, encoding='utf-8'); print(t); return 0


if __name__ == '__main__': sys.exit(main())
