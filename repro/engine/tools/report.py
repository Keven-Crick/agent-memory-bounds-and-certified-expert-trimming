#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Tables and figures from the recorded files.

  report.py data=FOLDER out=FOLDER [--check]

FOLDER holds base_MODEL.npz (tools/merge_base.py), cuts_MODEL.npz and arms_MODEL_pN.npz, and for the mixtures certify_MODEL.json, cuts_MODEL_own.npz, own_MODEL.npz, leads_MODEL.npz and words_MODEL.npz. Writes RESULTS.json, tables.md, pareto.svg, use.svg and exact.svg; if FOLDER of the results holds sessions.json (tools/sessions.py), its tables and curve are included. With --check it recomputes RESULTS.json and tables.md and compares.
Counts are exact. For agent work as a whole every kind counts the same, however many texts of it a model has read. Intervals are 95 percent: Wilson for shares of texts, and for shares of tokens a bootstrap over the
texts of each kind with a fixed seed.
"""
import json, os, sys
from math import comb
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(HERE), str(HERE / 'tools')]
import make_lean, probe, sessions

TITLE = dict(olmoe='OLMoE-1B-7B', qwen35='Qwen3.5-2B', qwen4='Qwen4-35B-A3B', glimmer='Muse-Glimmer-1.5-30B'); KIND = dict(olmoe='mixture', qwen35='dense', qwen4='mixture', glimmer='dense')
MODELS = ['olmoe', 'qwen35', 'qwen4', 'glimmer']; WRITTEN = ['reasoning', 'toolcall', 'code', 'planning', 'chat']; SUITES = probe.SUITES
r4 = lambda x: None if x is None else round(float(x), 4)


def wilson(k, n):
    if not n: return None
    z, p = 1.959964, k / n; m = (p + z * z / 2 / n) / (1 + z * z / n); h = z / (1 + z * z / n) * (p * (1 - p) / n + z * z / 4 / n / n) ** .5; return [r4(max(0, m - h)), r4(min(1, m + h))]


def arrays(f): return dict(np.load(f))      # read once; a file opened by numpy reads an array again at every access
def load(folder, kind, model): return [arrays(f) for f in sorted(Path(folder).glob('%s_%s_p*.npz' % (kind, model)))]


def text_rows(z, names, K):
    """what a file says about each of its texts; whether an answer is right is judged here from the recorded first choices"""
    at = np.searchsorted(z['text'], np.arange(len(z['item']) + 1)); chosen = [int(i) for i in z['item']]; ok = {n: probe.verdicts(I_, K, chosen, z[n + '.top'], z['want'], at) == 1 for n in ['-', *names]}; own = z['start'][int(z['pre']) + 1:] - z['start'][int(z['pre']):-1]
    for j, i in enumerate(z['item']):
        u, v = at[j], at[j + 1]; d = dict(item=int(i), right=bool(ok['-'][j]), n=int(v - u), rows=int(own[j]), nats=float(z['-.nll'][u:v].sum(dtype=np.float64)), first=float(z['-.nll'][u]) if v > u else 9.)
        for n in names: d[n] = dict(right=bool(ok[n][j]), same=int((z[n + '.top'][u:v] == z['-.top'][u:v]).sum()), kl=float(z[n + '.kl'][u:v].sum(dtype=np.float64)), nats=float(z[n + '.nll'][u:v].sum(dtype=np.float64)), bits=bool(z[n + '.same'][z['start'][int(z['pre']) + j]:z['start'][int(z['pre']) + j + 1]].all()), touched=int((z[n + '.mass'][z['start'][int(z['pre']) + j]:z['start'][int(z['pre']) + j + 1]] > 0).sum()) if n + '.mass' in z else None)
        yield d


def use_curve(U):
    """The most trivia output that a choice of units can take on the judged texts for a given part of the core output: all units by the ratio on these texts (no choice is better, Lean:
    byRatio_best), and by the ratio on the other half of the texts."""
    t, c = U.share('trivia', 1).ravel() / U.L, U.core(1).ravel() / U.L; t0, c0 = U.share('trivia', 0).ravel() / U.L, U.core(0).ravel() / U.L; out = {}; at = np.array([.005, .01, .02, .05, .1, .2, .3, .5])
    for name, ratio in (('best', t / np.maximum(c, 1e-300)), ('chosen_on_the_other_half', (t0 + .1 / U.U / U.L) / (c0 + .1 / U.U / U.L))): o = np.argsort(-ratio, kind='stable'); out[name] = [r4(x) for x in np.interp(at, np.r_[0, np.cumsum(c[o])], np.r_[0, np.cumsum(t[o])])]
    out['core_output_taken'] = at.tolist(); return out


def merge(parts, order, K):
    """all files together, text by text; a file may hold some of the texts and some of the cuts"""
    T = {}
    for z in parts:
        names = [str(n) for n in z['names']]
        for d in text_rows(z, names, K): t = T.setdefault(d['item'], d); assert all(t[k] == d[k] for k in ('right', 'n', 'rows', 'nats')); t.update({n: d[n] for n in names})
    full = [n for n in order if all(n in t for t in T.values())]; return full, [T[i] for i in sorted(T)]


def kinds(I, rows):
    """the judged texts of agent work, kind by kind"""
    return [T for T in ([d for d in rows if I[d['item']]['suite'] == s] for s in WRITTEN) if T]


def mean_of_kinds(W, num, den=lambda d: d['n']): return sum(sum(num(d) for d in T) / sum(den(d) for d in T) for T in W) / len(W)      # every kind counts the same, however many texts of it were read


def boot(W, num, seed=1, B=2000):
    """interval for mean_of_kinds: the texts of every kind are drawn again"""
    g = np.random.Generator(np.random.PCG64(seed)); q = 0
    for T in W: a, b = (np.array([f(d) for d in T], float) for f in (num, lambda d: d['n'])); i = g.integers(0, len(T), (B, len(T))); q = q + a[i].sum(1) / b[i].sum(1) / len(W)
    return [r4(x) for x in np.quantile(q, [.025, .975])]


def sign_test(a, b): return min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))      # exact, two-sided


def judge(I, names, rows, cuts):
    by = {s: {I[d['item']]['key']: d for d in rows if I[d['item']]['suite'] == s and d['right']} for s in ('trivia', 'lookup')}; pairs = [(by['trivia'][k], by['lookup'][k]) for k in by['trivia'] if k in by['lookup']]; out = {}
    for n in names:
        a = out[n] = dict(cuts[n]); of = lambda s: [d for d in rows if I[d['item']]['suite'] == s]
        for s in SUITES:
            R = of(s); w = [d for d in R if d['right']]
            if not R: continue
            v = a[s] = dict(texts=len(R), right_before=len(w), still_right=sum(d[n]['right'] for d in w)); v['interval'] = wilson(v['still_right'], v['right_before']); T = [d for d in R if d['n']]
            if s == 'trivia': v.update({k: '%d/%d' % (sum(d[n]['right'] for d in q), len(q)) for k, q in (('capitals', [d for d in w if I[d['item']]['relation'] == 'capital']), ('other_facts', [d for d in w if I[d['item']]['relation'] != 'capital']))})
            if T: N = sum(d['n'] for d in T); v.update(tokens=N, same_token=r4(sum(d[n]['same'] for d in T) / N), kl=r4(sum(d[n]['kl'] for d in T) / N), loss=[r4(sum(d['nats'] for d in T) / N), r4(sum(d[n]['nats'] for d in T) / N)])
        W = kinds(I, rows); m = lambda f: r4(mean_of_kinds(W, f))
        if W: a['work'] = dict(kinds=len(W), tokens=sum(d['n'] for T in W for d in T), same_token=m(lambda d: d[n]['same']), interval=boot(W, lambda d: d[n]['same']), kl=m(lambda d: d[n]['kl']), loss=[m(lambda d: d['nats']), m(lambda d: d[n]['nats'])], more_loss_interval=boot(W, lambda d: d[n]['nats'] - d['nats']))
        if W: a['work']['texts_with_every_first_choice_unchanged'] = '%d/%d' % (sum(d[n]['same'] == d['n'] for T in W for d in T), sum(map(len, W)))
        if W and W[0][0][n]['touched'] is not None: a['work']['tokens_that_would_use_a_cut_expert'] = r4(mean_of_kinds(W, lambda d: d[n]['touched'], lambda d: d['rows']))
        if pairs: q = [(f[n]['right'], s[n]['right']) for f, s in pairs]; x, y = q.count((False, True)), q.count((True, False)); a['same_facts'] = dict(facts=len(q), both_right=q.count((True, True)), forgotten_but_read=x, known_but_not_read=y, both_wrong=q.count((False, False)), p=float('%.2g' % sign_test(x, y)))
        a['texts_with_all_bits_unchanged'] = {s: '%d/%d' % (sum(d[n]['bits'] for d in of(s)), len(of(s))) for s in SUITES if of(s)}
    return out


def price_of_half(I, names, rows, B=1000):
    """What does it cost to make a model forget half of the facts that it knows? For each rule the first two neighbouring cuts between which half of the facts are gone, and there, by linear interpolation, how many
    first choices in agent work have changed, how many answers from a source and how many answers to commonsense questions are lost, and how much worse the reference
    text of agent work is predicted. The commonsense questions had no part in the choice of the cuts. Every kind of agent work counts the same. Intervals: bootstrap over the texts."""
    suite = lambda d: I[d['item']]['suite']; facts, look, sense = ([d for d in rows if suite(d) == s and d['right']] for s in ('trivia', 'lookup', 'commonsense')); work = kinds(I, rows); out = {}
    if not (facts and look and sense and work): return out
    N = [np.array([d['n'] for d in T], float) for T in work]; g = np.random.Generator(np.random.PCG64(2)); any_of = lambda x: g.integers(0, len(x), len(x)); draw = [(any_of(facts), [any_of(T) for T in work], any_of(look), any_of(sense)) for _ in range(B)]; every = lambda x: np.arange(len(x))
    for rule in ('trivia', 'idle', 'random'):
        cuts = sorted((n for n in names if n.split('-')[0] == rule and n.count('-') == 1), key=lambda n: float(n.split('-')[1]))
        if not cuts: continue
        lost, more = lambda T: np.array([[not d[n]['right'] for d in T] for n in cuts], float), lambda f: [np.array([[f(d[n], d) for d in T] for n in cuts], float) for T in work]; F, K, Q = lost(facts), lost(look), lost(sense); S, M = more(lambda a, d: d['n'] - a['same']), more(lambda a, d: a['nats'] - d['nats']); over = lambda X, j: np.r_[0, sum(x[:, i].sum(1) / m[i].sum() for x, m, i in zip(X, N, j)) / len(N)]

        def at(i, j, k, l):
            x, *Y = np.r_[0, F[:, i].mean(1)], over(S, j), np.r_[0, K[:, k].mean(1)], over(M, j), np.r_[0, Q[:, l].mean(1)]; q = np.flatnonzero(x >= .5)
            if not len(q): return None
            q = q[0]; t = (.5 - x[q - 1]) / (x[q] - x[q - 1]); return [y[q - 1] + t * (y[q] - y[q - 1]) for y in Y]
        full = at(every(facts), [every(T) for T in work], every(look), every(sense))
        if full is None: out[rule] = dict(reached=False, most_forgotten=r4(F.mean(1).max())); continue
        many = [v for v in (at(*d) for d in draw) if v is not None]; band = lambda c: [r4(x) for x in np.quantile([v[c] for v in many], [.025, .975])]; out[rule] = dict(reached=True, reached_at_most=cuts[int(np.flatnonzero(F.mean(1) >= .5)[0])], other_first_choice_in_agent_work=r4(full[0]), interval=band(0), lost_from_a_source=r4(full[1]), interval_source=band(1), extra_loss_in_agent_work=r4(full[2]), interval_loss=band(2), commonsense_lost=r4(full[3]), interval_commonsense=band(3), samples_that_reach_half=len(many))
    return out


def free_curve(B, U):
    """part of the experts that no token has used, against the number of tokens read; all texts but trivia, median over 20 random orders of the texts"""
    R = []
    for z in B:
        for p in '01':
            if p + '.route' in z: st, pre, rt = z[p + '.start'], int(z[p + '.pre']), z[p + '.route']; R += [(int(i), rt[st[pre + j]:st[pre + j + 1]]) for j, i in enumerate(z[p + '.item'])]
    R = [r for i, r in sorted(R, key=lambda x: x[0]) if I_[i]['suite'] != 'trivia']; g = np.random.Generator(np.random.PCG64(1)); return [[n, r4(k / U.L / U.U)] for n, k in sessions.curve([[R[q] for q in g.permutation(len(R))] for _ in range(20)], U.L, U.U)]


def new_prompts(B, U):
    """Does an exact cut stay exact on new prompts? All experts that no text of these kinds in split 0 uses are cut (prefixes count as used); the texts of split 1 are the new prompts. By the recorded
    choices: a prompt stays exact up to its first token that would have used a cut expert."""
    out = {}
    for name, kinds in (('agent', probe.AGENT), ('all_but_trivia', SUITES[1:])):
        used = U.gap[U.last] <= 0; T = []
        for z in B:
            for p in '01':
                if p + '.route' not in z: continue
                st, pre, rt = z[p + '.start'], int(z[p + '.pre']), z[p + '.route']
                for j, i in enumerate(z[p + '.item']):
                    x = I_[int(i)]
                    if x['suite'] in kinds: T.append((x['split'], x['suite'], rt[st[pre + j]:st[pre + j + 1]]))
        lay = np.arange(U.L)[None, :, None]
        for sp, _, a in T:
            if sp == 0: used[np.broadcast_to(lay, a.shape), a] = True
        v = out[name] = dict(experts_cut=r4(1 - used.mean()), chosen_on_texts=sum(t[0] == 0 for t in T), chosen_on_tokens=sum(len(t[2]) for t in T if t[0] == 0), new={}); first, length = {}, {}
        for sp, s, a in T:
            if sp: hit = ~used[lay, a].all((1, 2)); first.setdefault(s, []).append(int(np.argmax(hit)) if hit.any() else len(a)); length.setdefault(s, []).append(len(a)); v['touched_tokens'] = v.get('touched_tokens', 0) + int(hit.sum()); v['new_tokens'] = v.get('new_tokens', 0) + len(a)
        for s in first: v['new'][s] = dict(prompts=len(first[s]), exact=sum(a == b for a, b in zip(first[s], length[s])), median_exact_tokens=float(np.median(first[s])), median_length=float(np.median(length[s])))
    return out


def where_used(B, U, C, W):
    """part of the choices of experts that fall on the experts of a cut, by the words of a question and by the kind of text, on the judged half (all texts of the first pass, prefixes left out)"""
    lay, mark, out = np.arange(U.L)[None, :, None], {int(i): W['kind'][W['start'][j]:W['start'][j + 1]] for j, i in enumerate(W['item'])}, {}
    for n in [n for n in map(str, C['names']) if n in ('trivia-1', 'trivia-3', 'trivia-10')]:
        cut = np.unpackbits(C['cut.' + n])[:U.L * U.U].reshape(U.L, U.U) > 0; acc = {}
        for z in B:
            for p in '01':
                if p + '.route' not in z: continue
                st, pre, rt = z[p + '.start'], int(z[p + '.pre']), z[p + '.route']
                for j, i in enumerate(z[p + '.item']):
                    x = I_[int(i)]
                    if x['split'] != 1: continue
                    hit = cut[lay, rt[st[pre + j]:st[pre + j + 1]]].sum((1, 2)); k = mark.get(int(i)); parts = [(x['suite'], slice(None))] if k is None else [(x['suite'] + ', ' + w, k == q) for q, w in enumerate(('name asked about', 'other words', 'answer', 'search result'))]
                    for w, at in parts: v = acc.setdefault(w, [0, 0]); v[0] += len(hit[at]); v[1] += int(hit[at].sum())
        out[n] = {w: dict(tokens=v[0], part=r4(v[1] / (v[0] * U.L * U.k))) for w, v in acc.items() if v[0]}
    return out


WORK = ['agent_coding', 'agent_hard', 'agent_knowledge_work', 'agent_security', 'code_cpp', 'code_cuda', 'code_html', 'code_java', 'code_javascript', 'code_python', 'code_rust', 'hard_coding', 'refactor', 'repo', 'repo_from_spec', 'shell']      # kinds of text of the other data that are code or agent work
NAMED = [(20, 253, 'maths'), (24, 45, 'maths'), (37, 225, 'maths in LaTeX'), (39, 25, 'German'), (38, 252, 'Devanagari'), (29, 234, 'Python'), (21, 148, 'tool calls in JSON')]      # Khare, qwen-lab: layer, expert, kind of text


def other_data(U, Z, C):
    """part of the removal cost of a layer that the cut experts carry in the statistics of MouseWurX, mean over the layers; and what the experts named by Khare do on our texts"""
    c = Z['cost'].astype(np.float64); part = c / c.sum(1, keepdims=True); cut = {n: np.unpackbits(C['cut.' + n])[:U.L * U.U].reshape(U.L, U.U) for n in map(str, C['names'])}
    return dict(removal_cost_in_other_data=dict(kinds=[str(k) for k in Z['kinds']], work=WORK, never_chosen=int((Z['words'] == 0).sum()), tokens=int(Z['words'][0].sum()) // U.k, cuts={n: [r4(x) for x in (part * x_[:, :, None]).sum(1).mean(0)] for n, x_ in cut.items()}), named_experts=[dict(layer=l, expert=e, known_for=w, in_cuts=[n for n in cut if cut[n][l, e]], output={s: r4(U.share(s, 1)[l, e]) for s in SUITES[:7]}) for l, e, w in NAMED])


GROUPS = {'capitals': ('capital', 'capital of'), 'credits of films and music': ('director', 'composer', 'producer', 'screenwriter'), 'authors': ('author',), 'parents': ('father', 'mother')}      # the rest: other


SURE = .1      # nats: the whole model gives the first token of the answer more than 90 percent


def by_kind(rows, names):
    """which facts are still recalled, by what is asked for; `sure`: only those that the whole model is sure of, because facts of one kind could be lost just because they are known less well"""
    of = {r: g for g, q in GROUPS.items() for r in q}; out = {g: {} for g in [*GROUPS, 'other']}
    for d in rows:
        x = I_[d['item']]
        if x['suite'] == 'trivia' and d['right']:
            g = out[of.get(x['relation'], 'other')]; g['known'] = g.get('known', 0) + 1
            for q in [g] + ([g.setdefault('sure', {'known': 0})] if d['first'] < SURE else []):
                for n in names: q[n] = q.get(n, 0) + int(d[n]['right'])
            if d['first'] < SURE: g['sure']['known'] += 1
    return {g: v for g, v in out.items() if v}


def by_role(B, U):
    """One exact cut for each kind of agent work, or one for all of it? Experts that no text uses (prefixes left out), after all tokens read and after the same number of tokens (median over 20 orders of the texts); and how
    a cut of the experts that one half of the texts never uses does on the other half."""
    T, lay = {s: ([], []) for s in probe.CORE}, np.arange(U.L)[None, :, None]; g = np.random.Generator(np.random.PCG64(5)); size = lambda x: sum(map(len, x))
    for z in B:
        for p in '01':
            if p + '.route' not in z: continue
            st, pre, rt = z[p + '.start'], int(z[p + '.pre']), z[p + '.route']
            for j, i in enumerate(z[p + '.item']):
                x = I_[int(i)]
                if x['suite'] in T: T[x['suite']][x['split']].append(rt[st[pre + j]:st[pre + j + 1]])
    T = {s: v for s, v in T.items() if v[0] and v[1]}; n = min(size(v[0] + v[1]) for v in T.values()); T['all'] = tuple([a for s in T for a in T[s][h]] for h in (0, 1)); rows = []
    for s, (old, new) in T.items():
        every = old + new; used = np.zeros((U.L, U.U), bool)
        for a in old: used[np.broadcast_to(lay, a.shape), a] = True
        hit = [~used[lay, a].all((1, 2)) for a in new]; rows.append(dict(kind=s, tokens=size(every), never_chosen=sessions.unused(every, U.L, U.U, [size(every)])[0], same_number_of_tokens=n, never_chosen_then=float(np.median([sessions.unused([every[q] for q in g.permutation(len(every))], U.L, U.U, [n])[0] for _ in range(20)])), chosen_on_one_half=dict(experts=int((~used).sum()), new_texts=len(new), new_texts_exact=int(sum(not h.any() for h in hit)), tokens_that_need_one=r4(sum(h.sum() for h in hit) / size(new)))))
    return rows


def new_texts(z, U):
    """How often does a new text of the agent break a cut that was made for other ones? Cut are the experts that stay behind the eighth best one by at least d in all given texts; a text breaks the cut if it uses one of
    them. halves: made on the first half of the texts, tried on the second. leave_one_out: each text is tried on the cut made for all others; if the texts come in random order, the expected part is the chance that
    the next one breaks the cut."""
    q, split = z['lead'].reshape(len(z['item']), -1).astype(np.int32), np.array([I_[int(i)]['split'] for i in z['item']]); a, b = q[split == 0], q[split == 1]; two = np.partition(q, 1, 0)[:2]; first = q.argmin(0); rows = []
    for d in (1, 16, 64, 128, 256, 512, 768, 1024, 1536, 2048):
        cut = a.min(0) >= d; broken = int((b[:, cut] <= 0).any(1).sum()); sole = np.flatnonzero((two[0] <= 0) & (two[1] >= d)); loo = len(set(first[sole].tolist()))
        rows.append(dict(distance=d / 1024, experts_cut=r4((q.min(0) >= d).mean()), leave_one_out=dict(broken=loo, texts=len(q)), halves=dict(experts_cut=r4(cut.mean()), broken=broken, new_texts=len(b), interval=wilson(broken, len(b)))))
    return rows


def own_cuts(z, C, U):
    """every text under the cut that was made for it and under the cuts that were made for the others"""
    item = [int(i) for i in z['item']]; start, pre = z['start'], int(z['pre']); at = np.searchsorted(z['text'], np.arange(len(item) + 1)); rows = []
    for n in [str(n) for n in z['names']]:
        i = int(n.split('-')[1]); bits = [bool(z[n + '.same'][start[pre + j]:start[pre + j + 1]].all()) for j in range(len(item))]; me = item.index(i); other = np.concatenate([z[n + '.top'][at[j]:at[j + 1]] == z['-.top'][at[j]:at[j + 1]] for j in range(len(item)) if j != me]); cut = np.unpackbits(C['cut.' + n])[:U.L * U.U]
        rows.append(dict(item=i, kind=I_[i]['suite'], experts_cut=int(cut.sum()), share_of_experts=r4(cut.mean()), all_bits_unchanged=bits[me], other_texts_unchanged='%d/%d' % (sum(bits) - bits[me], len(item) - 1), same_token_on_other_texts=r4(other.mean())))
    return rows


def tokens_read(B, split):
    n = dict.fromkeys(probe.CORE, 0)
    for z in B:
        for p in '01':
            if p + '.item' in z:
                for j, i in enumerate(z[p + '.item']): x = I_[int(i)]; k = int(z[p + '.pre']) + j; n[x['suite']] = n.get(x['suite'], 0) + (int(z[p + '.start'][k + 1] - z[p + '.start'][k]) if x['split'] == split else 0)
    return {s: n[s] for s in probe.CORE}


def same_mix(U, B, G):
    """the floor for half of the trivia output if agent work is counted in the same way for all models: all tokens added up, in the mix of texts that the model with one common count (Glimmer, G) has read; with and without look-ups"""
    g = tokens_read([G], 1); norm = lambda m: m / np.maximum(m.sum(1, keepdims=True), 1e-300); whole = lambda x: np.floor(x * 2 ** 30).astype(np.int64).ravel(); t = whole(U.share('trivia', 1)); out = dict(tokens=g)
    if U.coarse: every = U.v[U.G('code', 1)]; use = [every, every - G['use.look'][1].astype(np.float64) * G['len']]
    else: n = tokens_read(B, 1); use = [sum(U.v[U.G(s, 1)] / n[s] * g[s] for s in probe.CORE if s not in skip) for skip in ((), ('lookup',))]
    for k, m in zip(('with_look_ups', 'without_look_ups'), use): out[k] = round(make_lean.limits(t, whole(norm(m)), (2,))[0][6] / 100, 6)
    return out


def results(folder):
    global I_
    I_ = json.loads(probe.load_suite_bytes().decode('utf-8'))['items']; out = {}; g = Path(folder) / 'base_glimmer.npz'; g = arrays(g) if g.exists() else None
    for m in MODELS:
        files = [Path(folder) / ('base_%s.npz' % m)]
        if not files[0].exists(): continue
        U = probe.Use(m, files); B = [arrays(f) for f in files]; v = out[m] = dict(model=TITLE[m], kind=KIND[m], layers=U.L, units_in_a_layer=U.U); K = {}
        for i, o in sorted(U.right.items()): q = K.setdefault(I_[i]['suite'], [0, 0]); q[0] += o == 1; q[1] += 1
        v['right'] = {s: '%d/%d' % tuple(K[s]) for s in SUITES if s in K and s in probe.EXACT}; pop = {}
        for i, o in U.right.items():
            if I_[i]['suite'] == 'trivia': q = pop.setdefault(I_[i]['stratum'], [0, 0]); q[0] += o == 1; q[1] += 1
        v['facts_by_popularity'] = {s: '%d/%d' % tuple(q) for s, q in sorted(pop.items())}; v['use'] = use_curve(U); v['limits'] = [dict(part_of_trivia_output=1 / l[0], price=[l[1], l[2]], gain=l[3], least_part_of_core_output=round(l[6] / 100, 6)) for l in make_lean.limits(*make_lean.shares(U), (4, 2))]      # for every choice of units; Lean: floor_of_gain
        if g: v['floor_with_the_same_mix_of_texts'] = same_mix(U, B, g)
        f = Path(folder) / ('other_%s.npz' % m)
        if f.exists() and (Path(folder) / ('cuts_%s.npz' % m)).exists(): v.update(other_data(U, np.load(f), np.load(Path(folder) / ('cuts_%s.npz' % m))))
        if U.k: v['unused_experts_by_tokens'] = free_curve(B, U); v['exact_cuts_on_new_prompts'] = new_prompts(B, U); v['cuts_by_role'] = by_role(B, U)
        cf = Path(folder) / ('cuts_%s.npz' % m); parts = load(folder, 'arms', m)
        if cf.exists() and parts: C = np.load(cf); cut = {str(n): dict(share_of_units=r4(np.unpackbits(C['cut.' + str(n)])[:U.L * U.U].mean()), trivia_output_taken=r4((U.share('trivia', 1) * np.unpackbits(C['cut.' + str(n)])[:U.L * U.U].reshape(U.L, U.U)).sum(1).mean()), core_output_taken=r4((U.core(1) * np.unpackbits(C['cut.' + str(n)])[:U.L * U.U].reshape(U.L, U.U)).sum(1).mean())) for n in C['names']}; names, rows = merge(parts, list(cut), probe.load(m)[1]); v['arms'] = judge(I_, names, rows, cut); v['facts_by_kind'] = by_kind(rows, names); v['price_of_half'] = price_of_half(I_, names, rows)
        f = Path(folder) / ('words_%s.npz' % m)
        if U.k and f.exists() and cf.exists(): v['where_used'] = where_used(B, U, np.load(cf), np.load(f))
        f = [Path(folder) / (n % m) for n in ('certify_%s.json', 'own_%s.npz', 'cuts_%s_own.npz')]
        if f[0].exists() and 'router' in (c := json.loads(f[0].read_text(encoding='utf-8'))): v['router'] = c['router']
        if all(x.exists() for x in f): c = json.loads(f[0].read_text(encoding='utf-8'))['certificates']; v['certificates'] = {k: dict(texts=x['texts'], tokens=sum(t['tokens'] for t in x['table']), experts_cut=[min(t['experts_cut'] for t in x['table']), max(t['experts_cut'] for t in x['table'])], faults=x['faults'], smallest_gap=r4(x['smallest_gap']), slack=r4(x['slack'])) for k, x in c.items()}; v['cuts_for_single_texts'] = own_cuts(np.load(f[1]), np.load(f[2]), U)
        f = Path(folder) / ('leads_%s.npz' % m)
        if f.exists(): v['new_agent_texts'] = new_texts(np.load(f), U)
    return out


def pct(x, d=1): return '-' if x is None else ('%.*f' % (d, 100 * x))


def tables(R):
    L = ['**What the whole models know.** Right answers of all texts read.', '', '| Model | Type | Layers x units | Facts | Same facts from a source | Tool calls | Results of sums | Commonsense | Everyday facts |', '|---|---|---|---|---|---|---|---|---|']
    for v in R.values(): L.append('| %s | %s | %d x %d | %s |' % (v['model'], v['kind'], v['layers'], v['units_in_a_layer'], ' | '.join(v['right'].get(s, '-') for s in ('trivia', 'lookup', 'toolcall', 'reasoning', 'commonsense', 'common'))))
    for m, v in R.items():
        if not any('work' in a for a in v.get('arms', {}).values()): continue
        L += ['', '**%s.** Share of the answers that are still right, and of the tokens with the same first choice, in percent; for agent work the mean over its kinds. Whole texts unchanged: the first choice is the same at every token of the reference text. Extra loss: how much worse the reference text of agent work is predicted, in nats for each token (whole model: %.2f).' % (v['model'], next(iter(v['arms'].values()))['work']['loss'][0]), '', '| Cut | Units cut | Trivia output taken | Core output taken | Facts | From a source | Tool calls | Sums | Commonsense | Everyday facts | Same token, agent work | Whole texts unchanged, agent work | Extra loss, agent work | Same token, prose |', '|' + '---|' * 14]
        a = next(iter(v['arms'].values())); told = ', '.join('%s %d' % (s, a[s]['texts']) + (' (%d right)' % a[s]['right_before'] if s in probe.EXACT else '') for s in SUITES if s in a); L[-4] += ' Texts judged, and how many of them the whole model answers right: %s.' % told
        for n, a in v['arms'].items(): f = lambda s: '-' if s not in a or not a[s]['right_before'] else '%d of %d' % (a[s]['still_right'], a[s]['right_before']) if a[s]['right_before'] < 10 else pct(a[s]['still_right'] / a[s]['right_before'], 0); L.append('| `%s` | %s | %s | %s | %s | %s | %s | %+.3f | %s |' % (n, pct(a['share_of_units']), pct(a['trivia_output_taken']), pct(a['core_output_taken']), ' | '.join(f(s) for s in ('trivia', 'lookup', 'toolcall', 'reasoning', 'commonsense', 'common')), '%s (%s-%s)' % tuple(pct(x) for x in (a['work']['same_token'], *a['work']['interval'])), a['work']['texts_with_every_first_choice_unchanged'].replace('/', ' of '), a['work']['loss'][1] - a['work']['loss'][0], pct(a['prose']['same_token']) if 'prose' in a and 'same_token' in a['prose'] else '-'))
    if any(v.get('facts_by_kind') for v in R.values()):
        L += ['', '**Which facts are lost?** Known facts that are still recalled, by what is asked for.', '', '| Model | Asked for | Known | ' + ' | '.join('`%s`' % n for n in ('trivia-1', 'trivia-3', 'trivia-10', 'random-10')) + ' |', '|---|---|---|' + '---|' * 4] + ['| %s | %s | %d | %s |' % (v['model'], g, q['known'], ' | '.join(str(q.get(n, '-')) for n in ('trivia-1', 'trivia-3', 'trivia-10', 'random-10'))) for v in R.values() for g, q in v.get('facts_by_kind', {}).items()]
        L += ['', '**Are the lost facts only the less certain ones?** The same count for the facts that the whole model is sure of: it gives the first token of the answer more than 90 %.', '', '| Model | Asked for | Known and sure | ' + ' | '.join('`%s`' % n for n in ('trivia-1', 'trivia-3', 'trivia-10', 'random-10')) + ' |', '|---|---|---|' + '---|' * 4] + ['| %s | %s | %d | %s |' % (v['model'], g, q['sure']['known'], ' | '.join(str(q['sure'].get(n, '-')) for n in ('trivia-1', 'trivia-3', 'trivia-10', 'random-10'))) for v in R.values() for g, q in v.get('facts_by_kind', {}).items() if 'sure' in q]
    if any(v.get('price_of_half') for v in R.values()):
        L += ['', '**The price of forgetting.** Where a rule has made a model forget half of the facts that it knew: tokens in agent work with another first choice, answers that it no longer reads from a source and lost answers to commonsense questions (these had no part in the choice), in percent, and the extra loss on the reference text of agent work, in nats for each token (linear between neighbouring cuts, 95 % intervals over texts).', '', '| Model | Type | Rule | Half of the facts are gone with | Other first choice in agent work | Lost from a source | Commonsense lost | Extra loss |', '|---|---|---|---|---|---|---|---|']
        for v in R.values():
            for n, q in v.get('price_of_half', {}).items(): L.append('| %s | %s | `%s` | %s |' % (v['model'], v['kind'], n, '`%s` at most | %s (%s-%s) | %s (%s-%s) | %s (%s-%s) | %.3f (%.3f-%.3f)' % (q['reached_at_most'], *(pct(x) for x in (q['other_first_choice_in_agent_work'], *q['interval'], q['lost_from_a_source'], *q['interval_source'], q['commonsense_lost'], *q['interval_commonsense'])), q['extra_loss_in_agent_work'], *q['interval_loss']) if q['reached'] else 'not reached, at most %s %% forgotten | - | - | - | -' % pct(q['most_forgotten'], 0)))
    if any('same_facts' in a for v in R.values() for a in v.get('arms', {}).values()):
        L += ['', '**The same facts, from memory and from a source.** Facts that the whole model answers right both ways. The last column is an exact sign test of columns 4 and 5.', '', '| Model | Cut | Both still right | Forgotten, but read from the source | Known, but not read from the source | Both wrong | p |', '|---|---|---|---|---|---|---|']
        for v in R.values():
            for n, a in v.get('arms', {}).items():
                if 'same_facts' in a: q = a['same_facts']; L.append('| %s | `%s` | %d of %d | %d | %d | %d | %.2g |' % (v['model'], n, q['both_right'], q['facts'], q['forgotten_but_read'], q['known_but_not_read'], q['both_wrong'], q['p']))
    if any('where_used' in v for v in R.values()):
        cols = [(v['model'], n, u) for v in R.values() for n, u in v.get('where_used', {}).items()]; words = ['%s, %s' % (s, w) for s in ('trivia', 'lookup') for w in ('name asked about', 'other words', 'answer', 'search result')] + SUITES[2:]
        L += ['', '**Where are the cut experts used?** Part of all choices of experts that fall on the experts of a cut, in percent, by the words of a question and by the kind of text.', '', '| Words | ' + ' | '.join('%s, `%s`' % c[:2] for c in cols) + ' |', '|---|' + '---|' * len(cols)] + ['| %s | %s |' % (w, ' | '.join(pct(c[2][w]['part']) if w in c[2] else '-' for c in cols)) for w in words if any(w in c[2] for c in cols)]
    L += ['', '**Use.** The most trivia output that any choice of units can take, in percent of a layer, when it takes the given part of the core output. In brackets what a choice by the other half of the texts takes.', '', '| Model | ' + ' | '.join('%g%% of core' % (100 * x) for x in next(iter(R.values()))['use']['core_output_taken'][1:7]) + ' |', '|---|' + '---|' * 6]
    for v in R.values(): L.append('| %s | %s |' % (v['model'], ' | '.join('%s (%s)' % (pct(a, 0), pct(b, 0)) for a, b in list(zip(v['use']['best'], v['use']['chosen_on_the_other_half']))[1:7])))
    L += ['', '**The floor.** The least part of the core output, in percent, that any choice of units takes when it takes at least a quarter or half of the trivia output (Lean: `floor_of_gain`; evaluated here with integers).', '', '| Model | A quarter | Half |', '|---|---|---|'] + ['| %s | %s | %s |' % (v['model'], *(pct(l['least_part_of_core_output'], 2) for l in v['limits'])) for v in R.values()]
    if all('floor_with_the_same_mix_of_texts' in v for v in R.values()):
        L += ['', '**The floor, counted in the same way for all models.** For Glimmer the use was added up over all tokens of agent work, for the others kind by kind. Here all models are counted like Glimmer, in the mix of texts that it has read (%s tokens). Look-ups have the form of the trivia questions, so the floor is also given without them. Half of the trivia output, in percent.' % ', '.join('%s %d' % x for x in next(iter(R.values()))['floor_with_the_same_mix_of_texts']['tokens'].items()), '', '| Model | Type | As above | Same mix | Same mix without look-ups |', '|---|---|---|---|---|']
        for v in R.values(): q = v['floor_with_the_same_mix_of_texts']; L.append('| %s | %s | %s | %s | %s |' % (v['model'], v['kind'], *(pct(x, 1) for x in (v['limits'][1]['least_part_of_core_output'], q['with_look_ups'], q['without_look_ups']))))
    if any('exact_cuts_on_new_prompts' in v for v in R.values()):
        L += ['', '**Does an exact cut stay exact on new texts?** Cut are all experts that no text of the first half uses; the texts of the second half are new. "Agent" means tool calls, plans and look-ups.', '', '| Model | Chosen on | Experts cut | New texts without a change | New tokens that would have used a cut expert |', '|---|---|---|---|---|']
        for v in R.values():
            for k, x in v.get('exact_cuts_on_new_prompts', {}).items(): L.append('| %s | %s, %d texts | %s%% | %s | %d of %d |' % (v['model'], 'agent' if k == 'agent' else 'all but trivia', x['chosen_on_texts'], pct(x['experts_cut']), '%d of %d' % (sum(y['exact'] for y in x['new'].values()), sum(y['prompts'] for y in x['new'].values())) if x['experts_cut'] else 'nothing to cut', x['touched_tokens'], x['new_tokens']))
    for v in R.values():
        q = v.get('cuts_by_role')
        if not q or not q[0]['never_chosen']: continue
        L += ['', '**One exact cut for each kind of agent work, or one for all?** %s with %d experts. Experts that no token has used: after all tokens read, and after the same number of tokens for each kind (median over 20 orders). Then a cut of the experts that one half of the texts never uses, tried on the other half.' % (v['model'], v['layers'] * v['units_in_a_layer']), '', '| Kind | Tokens | Never used | Never used after %d tokens | Cut chosen on one half | New texts without a change | New tokens that need a cut expert |' % q[0]['same_number_of_tokens'], '|' + '---|' * 7] + ['| %s | %d | %d | %.0f | %d | %d of %d | %s%% |' % (r['kind'], r['tokens'], r['never_chosen'], r['never_chosen_then'], r['chosen_on_one_half']['experts'], r['chosen_on_one_half']['new_texts_exact'], r['chosen_on_one_half']['new_texts'], pct(r['chosen_on_one_half']['tokens_that_need_one'])) for r in q]
    for v in R.values():
        if 'new_agent_texts' not in v: continue
        x = v['new_agent_texts']; L += ['', '**How often does a new text of the agent break an exact cut?** %s, tool calls, plans and look-ups. Cut are the experts that stay behind the chosen ones by at least the given distance in all texts that the cut is made for.' % v['model'], '', '| Distance | Cut made on the first half | New texts that break it | 95%% interval | Cut made for all %d texts | Each text against the cut for all others |' % x[0]['leave_one_out']['texts'], '|---|---|---|---|---|---|']
        for r in x: h, o = r['halves'], r['leave_one_out']; L.append('| %.3f | %s%% | %d of %d | %s | %s%% | %d of %d (%s%%) |' % (r['distance'], pct(h['experts_cut']), h['broken'], h['new_texts'], '%s to %s%%' % tuple(pct(q) for q in h['interval']), pct(r['experts_cut']), o['broken'], o['texts'], pct(o['broken'] / o['texts'])))
    if any('certificates' in v for v in R.values()):
        L += ['', '**Certified texts.** One cut for each text, and where a common cut exists, one for all texts of the agent.', '', '| Model | Cut for | Texts | Tokens | Experts cut | Smallest lead / slack | Texts with a changed bit | The same cuts on the other texts: first choice the same |', '|' + '---|' * 8]
        for v in R.values():
            for k, x in v.get('certificates', {}).items():
                o = v['cuts_for_single_texts']; e = v['layers'] * v['units_in_a_layer']; a = v.get('arms', {}).get('agent', {}).get('texts_with_all_bits_unchanged', {}); kept, n = (sum(t['all_bits_unchanged'] for t in o), len(o)) if k == 'own' else map(sum, zip(*[map(int, a[s].split('/')) for s in probe.AGENT if s in a])) if a else (0, 0)
                L.append('| %s | %s | %d | %d | %s%% | %.4f / %.4f | %d of %d | %s |' % (v['model'], 'the text itself' if k == 'own' else 'all of them', x['texts'], x['tokens'], ' to '.join(pct(q / e) for q in sorted(set(x['experts_cut']))), x['smallest_gap'], x['slack'], n - kept, n, '%s to %s%%' % (pct(min(t['same_token_on_other_texts'] for t in o), 0), pct(max(t['same_token_on_other_texts'] for t in o), 0)) if k == 'own' else '-'))
    for v in R.values():
        if 'removal_cost_in_other_data' not in v: continue
        e = v['removal_cost_in_other_data']; names = [n for n in ('trivia-3', 'trivia-10', 'skill-10', 'random-10', 'idle-40') if n in e['cuts']]; q = np.argsort([-x for x in e['cuts'][names[1]]], kind='stable')
        L += ['', '**The same experts in other data.** Part of the cost of taking experts out of a layer that the experts of each cut carry, in percent, mean over the layers. The costs are estimates by MouseWurX (Hugging Face, commit 5e9fbfc6) for a variant of %s on %d tokens of 31 kinds of text; `plain` is WikiText.' % (v['model'], e['tokens']), '', '| Text | ' + ' | '.join('`%s`' % n for n in names) + ' |', '|---|' + '---|' * len(names)] + ['| %s | %s |' % (e['kinds'][i], ' | '.join(pct(e['cuts'][n][i]) for n in names)) for i in q]
        L += ['', '**Experts that others have named.** Khare (qwen-lab, commit bbb3188d) found these experts of %s active on one kind of text. Part of the output of their layer on our texts, in percent, and the cuts that contain them.' % v['model'], '', '| Layer, expert | Known for | ' + ' | '.join(SUITES[:7]) + ' | In the cuts |', '|---|---|' + '---|' * 8] + ['| %d, %d | %s | %s | %s |' % (x['layer'], x['expert'], x['known_for'], ' | '.join(pct(x['output'][s]) for s in SUITES[:7]), ', '.join('`%s`' % n for n in x['in_cuts']) or '-') for x in v['named_experts']]
    for v in R.values():
        if 'router' not in v: continue
        t, w = v['router']['ties'], v['router']['weights']; way = dict((('binary32', 'over all experts, in binary32'), ('binary32, then BF16', 'over all experts, in binary32, the weights then rounded to BF16'), ('BF16', 'over all experts, in BF16'))); arms = [k for k in ('agent', 'own') if k in w]
        L += ['', '**A router in BF16.** Recorded scores of %s, %d tokens in %d layers. After rounding to BF16 the 8th and the 9th expert are level in %d of %d choices (%s%%; by layer %s to %s%%), in binary32 in %d. %d tokens have such a tie in at least one layer. The last chosen score lies between %s and %s.' % (v['model'], t['tokens'], v['layers'], t['level_in_BF16'], t['choices'], pct(t['level_in_BF16'] / t['choices']), pct(min(t['by_layer_in_BF16']) / t['tokens']), pct(max(t['by_layer_in_BF16']) / t['tokens']), t['level_in_binary32'], t['tokens_with_a_tie_in_BF16'], *t['last_chosen_score']), '', 'All 8 weights keep their bits when the router rows of the cut experts, which are never chosen here, are taken out, in percent of the choices. The scores are in BF16.', '', '| Softmax | ' + ' | '.join(dict(agent='common cut', own='the cuts for single texts')[k] for k in arms) + ' |', '|---|' + '---|' * len(arms)] + ['| %s | %s |' % (way[n], ' | '.join('%s (%d of %d)' % (pct(w[k][n] / w[k]['choices']), w[k][n], w[k]['choices']) for k in arms)) for n in way] + ['| over the chosen experts only | ' + ' | '.join('100, the other rows do not enter' for _ in arms) + ' |']
    return '\n'.join(L) + '\n'


def session_tables(S):
    """from sessions.json"""
    L = ['', '**Recorded sessions.** Qwen4-35B-A3B, %s tokens of an agent at work in 10 sessions on 8 tasks. The least used experts are chosen on the other tasks and on 32 chats.' % format(S['agent_tokens'], ','), '', '| Experts cut | Tokens until a session needs one (median) | The same for a random cut | Tokens that need a cut expert |', '|---|---|---|---|']
    for r in S['held_out_sessions']: L.append('| %d%% | %g | %g | %s%% |' % (r['cut_percent'], r['median_exact_tokens'], r['random_cut']['median_exact_tokens'], pct(r['tokens_that_touch_a_cut_expert'] / S['agent_tokens'])))
    L += ['', '**How long does a cut of all unused experts last?** Texts in random order. Predicted from what was seen so far: tokens watched, divided by the number of experts that exactly one of them has used (Good 1953).', '', '| Texts | Tokens watched | Experts unused so far | Used by one token only | Predicted mean wait, tokens | Observed mean wait | Observed median |', '|---|---|---|---|---|---|---|']
    for k, name in (('agent_sessions', 'agent'), ('chat_replies', 'chats')):
        for r in S['waits'][k]: L.append('| %s | %d | %d | %d | %.0f | %.0f | %g |' % (name, r['tokens_watched'], r['experts_cut'], r['experts_seen_once'], r['predicted_mean_wait'], r['observed_mean_wait'], r['observed_median_wait']))
    L += ['', '**Nothing cut, but not all experts in memory.** Expert loads per token in the same sessions, tokens one by one; every token uses 320 experts.', '', '| Experts that fit into memory | Any rule, at least | Least recently used | Fixed set from other tasks |', '|---|---|---|---|']
    for r in S['loads_per_token']: L.append('| %g%% | %.1f | %.1f | %.1f |' % (r['room_percent'], r['any_rule_at_least'], r['least_recently_used'], r['fixed_set']))
    if S['cuts_of_the_benchmark']:
        L += ['', '**The cuts of the benchmark on these sessions.**', '', '| Cut | Experts cut | Part of all choices that falls on them | Tokens until a session needs one (median) | Tokens that need a cut expert |', '|---|---|---|---|---|']
        for n, r in S['cuts_of_the_benchmark'].items(): L.append('| `%s` | %s%% | %s%% | %g | %s%% |' % (n, pct(r['experts_cut'] / S['experts']), pct(r['part_of_all_choices'], 2), r['median_exact_tokens'], pct(r['tokens_that_touch_a_cut_expert'] / S['agent_tokens'])))
    if S.get('cuts_with_a_distance'):
        L += ['', '**Does a wide safety distance help?** Cut are the experts that stay behind the chosen ones by at least this distance in the router score in all tool calls, plans and look-ups of the benchmark; tried on the recorded sessions. (How such cuts do on new texts of the benchmark is in the table above.)', '', '| Distance | Experts cut | Tokens until a session needs one (median) | Tokens that need a cut expert | Sessions that need none |', '|---|---|---|---|---|']
        for r in S['cuts_with_a_distance']: L.append('| %g | %d (%s%%) | %g | %s%% | %d of 10 |' % (r['distance'], r['experts_cut'], pct(r['experts_cut'] / S['experts']), r['median_exact_tokens'], pct(r['tokens_that_touch_a_cut_expert'] / S['agent_tokens']), r['sessions_without_a_touch']))
    return '\n'.join(L) + '\n'


# ---- figures ---------------------------------------------------------------------------------------------------------------------------------------------------------------
COL = dict(trivia='#c0392b', skill='#8e44ad', oracle='#e59866', idle='#1f618d', random='#7f8c8d', free='#1e8449', agent='#1e8449')
CM = dict(olmoe='#c0392b', qwen4='#1f618d', qwen35='#e59866', glimmer='#8e44ad')


def axes(x0, y0, w, h, xt, yt, title, xl, yl):
    s = ['<rect x="%g" y="%g" width="%g" height="%g" fill="none" stroke="#444"/>' % (x0, y0, w, h), '<text x="%g" y="%g" font-weight="bold">%s</text>' % (x0, y0 - 9, title), '<text x="%g" y="%g" text-anchor="middle">%s</text>' % (x0 + w / 2, y0 + h + 34, xl), '<text transform="translate(%g %g) rotate(-90)" text-anchor="middle">%s</text>' % (x0 - 38, y0 + h / 2, yl)]
    for p, t in xt: s += ['<line x1="%g" x2="%g" y1="%g" y2="%g" stroke="#ddd"/>' % (x0 + p * w, x0 + p * w, y0, y0 + h), '<text x="%g" y="%g" text-anchor="middle" fill="#555">%s</text>' % (x0 + p * w, y0 + h + 16, t)]
    for p, t in yt: s += ['<line x1="%g" x2="%g" y1="%g" y2="%g" stroke="#ddd"/>' % (x0, x0 + w, y0 + h - p * h, y0 + h - p * h), '<text x="%g" y="%g" text-anchor="end" fill="#555">%s</text>' % (x0 - 5, y0 + h - p * h + 4, t)]
    return s


def place(x, y, text, box, taken):
    """a place for a label next to its point, inside the box: the nearest one that meets no other label or point, or else the one that meets the fewest"""
    w, h, best = 5.4 * len(text), 11, None; near = [(7, -5), (7, 12), (-7 - w, -5), (-7 - w, 12), (-w / 2, -9), (-w / 2, 17)]; ring = [(r * c - (w if c < 0 else 0), -r * v) for r in (24, 36, 48, 62, 78, 96, 116) for c, v in ((.7, .7), (.95, .3), (-.7, .7), (-.95, .3), (.95, -.3), (.7, -.7), (-.95, -.3), (-.7, -.7), (.25, .97), (-.25, .97))]
    for dx, dy in near + ring:
        b = (x + dx, y + dy - h + 2, x + dx + w, y + dy + 2)
        if b[0] < box[0] + 2 or b[2] > box[2] + 45 or b[1] < box[1] + 2 or b[3] > box[3] - 2: continue
        n = sum(not (b[2] < t[0] or b[0] > t[2] or b[3] < t[1] or b[1] > t[3]) for t in taken)
        if best is None or n < best[0]: best = (n, b, dx, dy)
        if not n: break
    _, b, dx, dy = best; taken.append(b); return x + dx, y + dy


def svg(w, h, body): return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" font-family="Helvetica,Arial,sans-serif" font-size="12">\n<rect width="%d" height="%d" fill="#fff"/>\n%s\n</svg>\n' % (w, h, w, h, '\n'.join(body))


def pareto(R):
    ms = [m for m in ('qwen4', 'glimmer', 'olmoe', 'qwen35') if m in R and any('work' in a for a in R[m].get('arms', {}).values())]; s = []; W, H = 300, 230
    for q, m in enumerate(ms):
        x0, y0 = 70 + (q % 2) * 390, 50 + (q // 2) * 330; top = .3; s += axes(x0, y0, W, H, [(t / 100, '%d' % t) for t in (0, 25, 50, 75, 100)], [(t / 100 / top, '%d' % t) for t in (0, 10, 20, 30)], '%s (%s)' % (R[m]['model'], R[m]['kind']), 'facts forgotten, %', 'other first choice in agent work, %'); P = {}
        for n, a in R[m]['arms'].items():
            if a.get('trivia', {}).get('right_before'): x = 1 - a['trivia']['still_right'] / a['trivia']['right_before']; y = min(top, 1 - a['work']['same_token']); P.setdefault(n.split('-')[0], []).append((a['share_of_units'], x0 + x * W, y0 + H - y / top * H, n)); s += ['<line x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke="%s" stroke-opacity="0.45"/>' % (x0 + x * W, x0 + x * W, *(y0 + H - min(top, 1 - q) / top * H for q in a['work']['interval']), COL[n.split('-')[0]])]      # 95 % interval over texts
        taken = [(x - 4, y - 4, x + 4, y + 4) for pts in P.values() for _, x, y, _ in pts]; labels = []
        for rule, pts in P.items():
            pts.sort(); d = ' '.join('%.1f,%.1f' % p[1:3] for p in ([(0, x0, y0 + H)] if rule in ('trivia', 'idle') else []) + pts)
            if rule in ('trivia', 'idle'):
                s.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.6"/>' % (d, COL[rule])); line = [(x0, y0 + H)] + [p[1:3] for p in pts]
                for (a, b), (c, e) in zip(line, line[1:]): k = max(1, int(max(abs(c - a), abs(e - b)) / 6)); taken += [(a + (c - a) * i / k - 1.5, b + (e - b) * i / k - 1.5, a + (c - a) * i / k + 1.5, b + (e - b) * i / k + 1.5) for i in range(k)]      # labels keep off the lines
            for u, x, y, n in pts: s.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s"/>' % (x, y, COL[rule])); labels.append((x, y, n if rule in ('free', 'agent') else '%s %g%%' % (rule, round(100 * u, 1)), COL[rule]))
        for x, y, text, c in sorted(labels, key=lambda q: (-q[0], q[1])): u, v = place(x, y, text, (x0, y0, x0 + W, y0 + H), taken); s.append(('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="0.6"/>' % (x, y, u + (0 if u > x else 5.4 * len(text)), v - 3, c) if abs(v - y) > 20 else '') + '<text x="%.1f" y="%.1f" font-size="10" fill="%s">%s</text>' % (u, v, c, text))
    return svg(790, 50 + 330 * ((len(ms) + 1) // 2) + 10, s)


def use_figure(R):
    W, H = 420, 300; s = axes(70, 40, W, H, [(t / 50, '%d' % t) for t in (0, 10, 20, 30, 40, 50)], [(t / 100, '%d' % t) for t in (0, 25, 50, 75, 100)], 'Can any choice of units separate the two uses?', 'output in agent work taken, % of a layer', 'output on trivia taken, %')
    for q, (m, v) in enumerate(R.items()):
        for k, dash in (('best', ''), ('chosen_on_the_other_half', ' stroke-dasharray="5 4"')): s.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.8"%s/>' % (' '.join('%.1f,%.1f' % (70 + x / .5 * W, 40 + H - y * H) for x, y in zip([0] + v['use']['core_output_taken'], [0] + v['use'][k])), CM[m], dash))
        s += ['<line x1="505" x2="530" y1="%d" y2="%d" stroke="%s" stroke-width="3"/>' % (60 + 20 * q, 60 + 20 * q, CM[m]), '<text x="536" y="%d">%s (%s)</text>' % (64 + 20 * q, v['model'], v['kind'])]
    s += ['<line x1="70" y1="%d" x2="%d" y2="%g" stroke="#bbb"/>' % (40 + H, 70 + W, 40 + H / 2), '<text x="505" y="160">solid: best possible choice</text>', '<text x="505" y="178">dashed: chosen on other texts</text>', '<text x="505" y="196" fill="#888">grey: no separation at all</text>']; return svg(750, 400, s)


def exact_figure(R, S):
    """experts that no token has used yet, against the number of tokens read"""
    W, H = 420, 300; lo, hi = 1, 4.8; px = lambda n: 70 + (np.log10(n) - lo) / (hi - lo) * W; top = 1; py = lambda y: 40 + H - y / top * H; s = axes(70, 40, W, H, [((q - lo) / (hi - lo), t) for q, t in ((1, '10'), (2, '100'), (3, '1,000'), (4, '10,000'))], [(t / 100 / top, '%d' % t) for t in (0, 25, 50, 75, 100)], 'How long do experts stay unused?', 'tokens read', 'experts that no token has used, %'); L = [(v['model'] + ', texts of the benchmark', CM[m], '', v['unused_experts_by_tokens']) for m, v in R.items() if 'unused_experts_by_tokens' in v]
    if S: L.append(('Qwen4-35B-A3B, recorded agent sessions', CM['qwen4'], ' stroke-dasharray="5 4"', [[n, k / S['experts']] for n, k in S['unused_after_tokens']]))
    for q, (name, c, dash, pts) in enumerate(L): s += ['<polyline points="%s" fill="none" stroke="%s" stroke-width="1.8"%s/>' % (' '.join('%.1f,%.1f' % (px(n), py(min(top, y))) for n, y in pts), c, dash), '<line x1="505" x2="530" y1="%d" y2="%d" stroke="%s" stroke-width="3"%s/>' % (60 + 20 * q, 60 + 20 * q, c, dash), '<text x="536" y="%d">%s</text>' % (64 + 20 * q, name)]
    return svg(800, 400, s)


def main():
    a = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x); out = Path(a['out']); R = results(a['data']); j = json.dumps(R, indent=1) + '\n'; f = out / 'sessions.json'; S = json.loads(f.read_text(encoding='utf-8')) if f.exists() else None; t = tables(R) + (session_tables(S) if S else '')
    if '--check' in sys.argv: ok = (out / 'RESULTS.json').read_text(encoding='utf-8') == j and (out / 'tables.md').read_text(encoding='utf-8') == t; print('results and tables', 'reproduced' if ok else 'DIFFER'); return not ok
    out.mkdir(parents=True, exist_ok=True); (out / 'RESULTS.json').write_text(j, encoding='utf-8'); (out / 'tables.md').write_text(t, encoding='utf-8'); (out / 'pareto.svg').write_text(pareto(R), encoding='utf-8'); (out / 'use.svg').write_text(use_figure(R), encoding='utf-8'); (out / 'exact.svg').write_text(exact_figure(R, S), encoding='utf-8'); print(t); return 0


if __name__ == '__main__': sys.exit(main())
