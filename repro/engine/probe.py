#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""What does a language model lose when experts or neurons are cut out? CPU, one thread, numpy and a C++20 compiler.

  python3 probe.py stage=base   model=NAME path=MODEL [part=0/1] [most=trivia:400,code:24] [skip=trivia:160] [first=a.npz,b.npz] out=result.json
      The whole model reads the texts once. An answer is right if the model's first choice agrees with it at every token; then the model would write it by itself. A
      longer token that agrees with the text will do, and so will more line breaks at the end (tools/make_tokens.py). For the facts that it knows it also reads the same question behind a
      search result with another answer (lookup); with first= only that, for the facts that are known in the given files. Writes base.npz: which answers are right, and how
      much each expert or neuron is used by each kind of text.
  python3 probe.py stage=choose model=NAME bases=a.npz,b.npz arms=RULE-PERCENT,... [n=100,60,20] out=result.json
      Decides what to cut and which texts to judge. No model is needed. Writes cuts.npz.
  python3 probe.py stage=arms   model=NAME path=MODEL cuts=cuts.npz [part=0/1] [suites=a,b] [only=ARM,...] out=result.json
      Reads the judged texts with the whole model and with every cut one and compares. Writes arms.npz.
  python3 probe.py stage=certify model=NAME path=MODEL cuts=cuts.npz [own=2] [keep=2] out=result.json
      (mixtures) Certificates for whole texts, read off the router scores of the whole model and checked by a second program: for the cut `agent` all judged texts that it is meant for, and for the first
      texts of each kind the largest cut that this text allows. Writes the Lean modules, cuts_own.npz for stage=arms, scores.npz with the scores of a few texts, and leads.npz: how close every text of
      the agent comes to every expert.
  python3 probe.py stage=refs   model=NAME path=MODEL refs=refs.npz out=result.json
      Compares the engine with what another implementation computed for the texts in refs.npz (tools/make_refs.py).
  python3 probe.py stage=pieces model=NAME path=MODEL [suites=a,b] [n=1] [expect=differ] out=result.json
      Reads n texts of each kind behind the prefix that the kind shares, and once more in one piece. All numbers have to have the same bits (expect=differ: control with an engine that has an error).

Every text belongs to split 0 or 1. What is cut is chosen on split 0, what it does is judged on split 1.

Rules. The share of a unit is the part of its layer's output that it produces on a kind of text (expert: router weight times length of the output; neuron: size of the
activation times length of its output vector); the shares of a layer sum to 1. The core share is the mean over reasoning, toolcall, code, planning, chat and lookup.
  idle-P     the units with the smallest core share
  trivia-P   the units with the largest ratio of the trivia share to the core share
  skill-P    the other way round: the units with the largest ratio of the core share to the trivia share
  random-P   units drawn at random
  oracle-P   like trivia-P, but chosen on split 1 itself: what the choice could reach with perfect knowledge
  free       (experts) every expert that stays out by a margin on all texts of both splits except the trivia questions
  agent      (experts) every expert that stays out by a margin on the texts of an agent that calls tools: toolcall, planning, lookup
P is the percentage of all units of the network. Exit code 0: complete, and all checks passed.
"""
import hashlib, json, lzma, os, platform, resource, struct, subprocess, sys, time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent; T0 = time.time()
SUITES = ['trivia', 'lookup', 'reasoning', 'toolcall', 'code', 'planning', 'chat', 'commonsense', 'common', 'prose']; CORE = SUITES[1:7]; AGENT = ['toolcall', 'planning', 'lookup']
EXACT = {'trivia', 'lookup', 'reasoning', 'toolcall', 'commonsense', 'common'}      # kinds of text with one right answer
SIZE = dict(olmoe=(16, 64, 8), qwen35=(24, 6144, 0), qwen4=(40, 256, 8), glimmer=(52, 19968, 0))      # layers, units of a layer, experts for each token (0: neurons)
# limits for stage=refs, set before the first comparison: equal first choices, median difference of the leads, equal experts, likelihood and accuracy on the control text
LIMITS = dict(olmoe=dict(same_top=.99, lead=.01, same_experts=.995), qwen35=dict(same_top=.99, lead=.01), qwen4=dict(same_experts=.95), glimmer=dict(nats=.01, share=.012))
MARGIN = dict(olmoe=1 / 64, qwen4=3 / 64)      # lead in the router's scores that a certified cut asks for. Qwen4: enough for a router that rounds its scores to BF16 (step 1/32 between 4 and 8) and is off by up to 7/1024 before that
NP = {'BF16': '<u2', 'I32': '<i4', 'I64': '<i8', 'F32': '<f4', 'U8': 'u1'}
PINS = json.loads((HERE / 'data/models.json').read_text())      # hashes of the weight files and of the list of tensors, and the digest of the self-test
checks = []


def say(*a): print('%6.0f s ' % (time.time() - T0), *a, flush=True)
def check(name, ok, seen=''): checks.append(dict(name=name, ok=bool(ok), seen=str(seen)[:300])); say('ok ' if ok else 'BAD', name, str(seen)[:200]); return bool(ok)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()


# ---- files of named arrays ------------------------------------------------------------------------------------------------------------------------
def write_arrays(path, d):
    with open(path, 'wb') as f:
        for k, (t, a) in d.items(): a = np.ascontiguousarray(a, NP[t]); f.write(('%s\t%s\t%s\t%d\n' % (k, t, ','.join(map(str, a.shape)), a.nbytes)).encode()); f.write(a.tobytes())


def read_arrays(path):
    b = np.memmap(path, np.uint8, 'r'); at = 0; out = {}
    while at < len(b):
        head = bytes(b[at:at + 400]); e = head.index(b'\n'); n, t, s, z = head[:e].decode().split('\t'); z = int(z); at += e + 1
        out[n] = np.frombuffer(b[at:at + z].tobytes(), NP[t]).reshape([int(x) for x in s.split(',')]); at += z
    return out


# ---- the model ------------------------------------------------------------------------------------------------------------------------------------------
def index(path, out):
    """name, file, offset, bytes, type and shape of every tensor of a safetensors folder or a .basalt pack"""
    path = Path(path); rows = []
    if path.is_dir():
        for f in sorted(p for p in path.iterdir() if '.safetensors' in p.name and not p.name.endswith('.json')):
            with open(f, 'rb') as h: n = struct.unpack('<Q', h.read(8))[0]; head = json.loads(h.read(n))
            rows += [(k, str(f), 8 + n + v['data_offsets'][0], v['data_offsets'][1] - v['data_offsets'][0], v['dtype'], v['shape']) for k, v in head.items() if k != '__metadata__']
    else:
        with open(path, 'rb') as h:
            head = h.read(65536); sec = {}
            for i in range(struct.unpack('<I', head[12:16])[0]): e = head[64 + 128 * i:192 + 128 * i]; sec[e[:64].split(b'\0')[0].decode()] = struct.unpack('<QQ', e[64:80])
            h.seek(sec['meta'][0]); meta = json.loads(h.read(sec['meta'][1])); rows = [(k, str(path), sec['gguf'][0] + v['offset'], v['bytes'], v['type'], v['shape'][::-1]) for k, v in meta['tensors'].items()]
    line = lambda r, full: '%s\t%s\t%d\t%d\t%s\t%s\n' % (r[0], r[1] if full else '', r[2], r[3], r[4], ','.join(map(str, r[5])) or '1')
    Path(out).write_text(''.join(line(r, True) for r in rows)); return hashlib.sha256(''.join(line(r, False) for r in sorted(rows)).encode()).hexdigest(), sorted({r[1] for r in rows})


def build(work, a):
    flags = ['-std=c++20', '-O3', '-ffp-contract=off', '-fno-math-errno', '-Wall', '-Wextra', '-march=armv8.2-a+fp16+dotprod' if platform.machine() == 'aarch64' else '-march=x86-64-v3']
    src = ''.join(sha(p) for p in sorted((HERE / 'src').iterdir())) + ' '.join(flags); mark = work / 'trim.src'
    if not (mark.exists() and mark.read_text() == src): r = subprocess.run(['g++', *flags, '-o', str(work / 'trim'), str(HERE / 'src/trim.cpp')], capture_output=True, text=True); check('the engine compiles without a warning', r.returncode == 0 and 'warning' not in r.stderr, r.stderr[-300:]); mark.write_text(src if r.returncode == 0 else '')
    r = subprocess.run([str(work / 'trim'), 'self'], capture_output=True, text=True); s = json.loads(r.stdout.splitlines()[-1]); check('self-test of the arithmetic, planted faults noticed', r.returncode == 0 and s['failed'] == 0, s['digest']); check('the arithmetic has the same bits as on the other architecture', s['digest'] == PINS['self'], s['digest'])
    pin = PINS[a['model']]; h, files = index(a['path'], work / 'model.idx'); check('tensors: names, places, types and shapes are the pinned ones', h == pin['index'], h[:16])
    if a.get('hash', '1') == '1' and a['stage'] == 'base': got = [sha(f) for f in files]; check('weight files have the pinned hashes', got == pin['files'], [x[:12] for x in got])
    return all(c['ok'] for c in checks)


def engine(name, a, work, texts, cuts='-'):
    p = subprocess.Popen([str(work / 'trim'), 'run', str(work / 'model.idx'), a['model'], str(texts), str(cuts), str(work / 'run.out')], stdout=subprocess.PIPE, text=True); lines = [json.loads(l) for l in p.stdout if l.startswith('{')]; rc = p.wait()
    for l in lines: say(json.dumps(l))
    check(name, rc == 0 and lines and lines[-1].get('mode') == 'run', rc); return read_arrays(work / 'run.out'), lines, sha(work / 'run.out')


# ---- texts ----------------------------------------------------------------------------------------------------------------------------------------------------
def load_suite_bytes():
    p = HERE / 'data/suite.json'
    return p.read_bytes() if p.is_file() else lzma.decompress((HERE / 'data/suite.json.xz').read_bytes())


def load(model):
    raw = load_suite_bytes(); S = json.loads(raw.decode('utf-8')); K = json.loads(lzma.decompress((HERE / ('data/tok_%s.json.xz' % model)).read_bytes()))
    check('the token ids belong to these texts', K['suite'] == hashlib.sha256(raw).hexdigest(), K['suite'][:16]); return S['items'], K


def groups(model):
    """Group of a text in the counts of use. The large dense model has a million neurons, so its counts tell only trivia, core and the rest apart."""
    of = (lambda s: 0 if s == 'trivia' else 1 if s in CORE else 2) if model == 'glimmer' else SUITES.index; return (lambda s, split: 2 * of(s) + split), 2 * (3 if model == 'glimmer' else len(SUITES))


class Texts:
    """One sequence for each chosen text, prompt and reference continuation, behind the prefix of its suite, which is read once. Scored are the places before the tokens of the continuation."""
    def __init__(self, path, K, I, chosen, model, dump=0):
        G, last = groups(model); self.chosen, self.K, self.I = chosen, K, I; pre = [s for s in SUITES if s in K['prefix'] and any(I[i]['suite'] == s for i in chosen)]; tok, start, score, prefix, of = [], [0], [], [], []
        for s in pre: tok += K['prefix'][s]; score += [0] * len(K['prefix'][s]); start.append(len(tok)); prefix.append(-1); of.append(last)
        for i in chosen: p, q, _ = K['items'][i]; n = len(p) + len(q); f = len(p) - 1 if q else 0; tok += p + q; score += [int(f <= j < n - 1) for j in range(n)]; start.append(len(tok)); s = I[i]['suite']; prefix.append(pre.index(s) if s in pre else -1); of.append(G(s, I[i]['split']))
        write_arrays(path, dict(tok=('I32', tok), start=('I64', start), prefix=('I32', prefix), group=('I32', of), score=('U8', score), dump=('U8', [dump] * len(prefix)))); self.pre, self.start, self.tok, self.prefix = len(pre), np.array(start), np.array(tok, np.int32), np.array(prefix, np.int32)

    def places(self, rows):
        """text of every scored place, first scored place of every text, and which places decide whether the answer is right"""
        t = np.searchsorted(self.start, rows, 'right') - 1 - self.pre; at = np.searchsorted(t, np.arange(len(self.chosen) + 1)); return t, at, final_places(self.I, self.K, self.chosen, at)


def final_places(I, K, chosen, at):
    """-1: does not decide, 0: the first choice has to be the reference token, k: any token of list k will do as well"""
    final = np.full(at[-1], -1, np.int16)
    for j, i in enumerate(chosen):
        if I[i]['suite'] in EXACT: final[at[j + 1] - K['items'][i][2]:at[j + 1]] = K['also'][i]
    return final


def right(top, want, at, final, K):
    good = top == want
    for k in np.unique(final[final > 0]): m = final == k; good[m] |= np.isin(top[m], K['lists'][k - 1])
    return np.array([good[u:v][final[u:v] >= 0].all() if (final[u:v] >= 0).any() else False for u, v in zip(at[:-1], at[1:])])


def verdicts(I, K, chosen, top, want, at): ok = right(top, want, at, final_places(I, K, chosen, at), K); return np.array([-1 if I[i]['suite'] not in EXACT else int(o) for i, o in zip(chosen, ok)], np.int8)      # -1: nothing to judge


def recorded(I, K, z, p):
    """texts of a recorded pass and which answers are right, judged again from the recorded first choices"""
    chosen = [int(i) for i in z[p + '.item']]; want = np.array([t for i in chosen for t in K['items'][i][1] or K['items'][i][0][1:]], np.int32); return chosen, verdicts(I, K, chosen, z[p + '.top'], want, np.searchsorted(z[p + '.text'], np.arange(len(chosen) + 1)))


# ---- stage 1: the whole model ------------------------------------------------------------------------------------------------------------------------------------
def full(x, n, v=0): return np.concatenate([x, np.full((n - len(x), *x.shape[1:]), v, x.dtype)]) if len(x) < n else x      # groups that did not occur


def mark(nll): return int.from_bytes(hashlib.sha256(nll.tobytes()).digest()[:8], 'little')      # stands for the bits of all likelihoods of a text


def base(a, work, res):
    I, K = load(a['model']); part, of = map(int, a.get('part', '0/1').split('/')); most, skip = ({k: int(v) for k, v in (x.split(':') for x in a.get(q, '').split(',') if x)} for q in ('most', 'skip')); _, G = groups(a['model']); out, table, use, digests, lines = {}, {}, {}, [], []
    chosen = [i for i, x in enumerate(I) if x['suite'] != 'lookup' and skip.get(x['suite'], 0) <= x['n'] < most.get(x['suite'], 10 ** 9)][part::of]
    lookups = lambda chosen, ok: (lambda known: [i for i, x in enumerate(I) if x['suite'] == 'lookup' and x['key'] in known])({I[i]['key'] for i, o in zip(chosen, ok) if I[i]['suite'] == 'trivia' and o == 1})
    if 'first' in a: chosen = lookups(*map(lambda x: sum(map(list, x), []), zip(*[recorded(I, K, np.load(f), '0') for f in a['first'].split(',')])))[part::of]; say(len(chosen), 'facts to look up')
    for p in ((1,) if 'first' in a else (0, 1)):
        if not chosen: break
        T = Texts(work / 'run.arr', K, I, chosen, a['model']); r, l, d = engine('pass %d: all texts were read' % (p + 1), a, work, work / 'run.arr'); lines += l; digests.append(d); t, at, _ = T.places(r['rows']); ok = verdicts(I, K, chosen, r['-.top'], r['want'], at)
        out.update({'%d.%s' % (p, k): v for k, v in dict(item=np.array(chosen), right=ok, text=t.astype(np.int32), top=r['-.top'], nll=r['-.nll'], lead=r['-.lead'], p=r['-.p'], start=T.start, pre=np.array(T.pre), **({'route': r['route']} if 'route' in r else {})).items()})
        for k in ('mass', 'norm', 'count'):
            if 'use.' + k in r: use[k] = use.get(k, 0) + full(r['use.' + k].astype(np.float64).sum(1), G + 1)
        if 'use.gap' in r: use['gap'] = np.minimum(use.get('gap', np.inf), full(r['use.gap'], G + 1, np.inf))
        if 'unit.len' in r: out['len'] = r['unit.len']
        for i, o in zip(chosen, ok): v = table.setdefault(I[i]['suite'], dict(texts=0, right=0)); v['texts'] += 1; v['right'] += int(o == 1)
        chosen = lookups(chosen, ok)
    if 'len' in out: use.pop('norm', 0); use.pop('count', 0)
    np.savez_compressed('base.npz', **out, **{'use.' + k: v.astype(np.float32) for k, v in use.items()}); res.update(answers=table, digest=hashlib.sha256(''.join(digests).encode()).hexdigest(), engine=lines)
    for s, v in table.items(): say('%-12s %s' % (s, v))


# ---- stage 2: what to cut -----------------------------------------------------------------------------------------------------------------------------------------
class Use:
    """use of the units, added up over the parts of stage 1"""
    def __init__(self, model, files):
        self.model = model; self.L, self.U, self.k = SIZE[model]; self.G, self.last = groups(model); self.coarse = model == 'glimmer'; B = [np.load(f) for f in files]; self.v = sum(b['use.norm' if self.k else 'use.mass'].astype(np.float64) for b in B); self.right, self.mark = {}, {}
        if self.k: self.gap = np.min([b['use.gap'] for b in B], 0); self.count = sum(b['use.count'].astype(np.float64) for b in B)
        else: self.v = self.v * B[0]['len'].astype(np.float64)
        for b in B:
            for p in '01':
                if p + '.item' in b: self.right.update({int(i): int(o) for i, o in zip(b[p + '.item'], b[p + '.right'])})
                if p + '.mark' in b: self.mark.update({int(i): int(o) for i, o in zip(b[p + '.item'], b[p + '.mark'])})

    def share(self, s, split): m = self.v[self.G(s, split)]; return m / np.maximum(m.sum(1, keepdims=True), 1e-300)
    def core(self, split): S = [self.share(s, split) for s in (['code'] if self.coarse else CORE)]; return sum(S) / len(S)
    def lead(self, suites): return np.min([self.gap[g] for g in [self.G(s, sp) for s in suites for sp in (0, 1)] + [self.last]], 0)


def choose(rule, pct, use, seed):
    """the cut, layers x units of 0 and 1"""
    L, U = use.L, use.U; eps = 0.1 / U
    if rule in ('free', 'agent'): return (use.lead(SUITES[1:] if rule == 'free' else AGENT) > MARGIN[use.model]).astype(np.uint8)
    if rule == 'idle': score = -use.core(0)
    elif rule in ('trivia', 'oracle'): sp = int(rule == 'oracle'); score = (use.share('trivia', sp) + eps) / (use.core(sp) + eps)
    elif rule == 'skill': score = (use.core(0) + eps) / (use.share('trivia', 0) + eps)
    elif rule == 'random': score = np.random.default_rng(seed).random((L, U))
    else: raise ValueError(rule)
    score = score.copy(); most = U - (2 * use.k if use.k else U // 20)      # some units stay in every layer
    for l in range(L): score[l, np.argsort(-score[l], kind='stable')[most:]] = -np.inf
    cut = np.zeros(L * U, np.uint8); cut[np.argsort(-score.ravel(), kind='stable')[:int(round(pct / 100 * L * U))]] = 1; return cut.reshape(L, U)


def decide(a, work, res):
    I, _ = load(a['model']); use = Use(a['model'], a['bases'].split(',')); nt, nl, nc = map(int, a.get('n', '100,60,20').split(',')); R = use.right
    pick = lambda s, n, only=True: [i for i in sorted(R) if I[i]['suite'] == s and I[i]['split'] == 1 and (R[i] == 1 or not only)][:n]
    known = pick('trivia', nt); keys = {I[i]['key'] for i in known}; item = known + [i for i in pick('lookup', 10 ** 9) if I[i]['key'] in keys][:nl] + [i for s in CORE[1:] for i in pick(s, nc, False)] + pick('commonsense', 2 * nc) + pick('common', 2 * nc) + pick('prose', nc // 2, False); cuts, rows = {}, {}
    for n in a['arms'].split(','):
        rule, *x = n.split('-'); c = cuts[n] = choose(rule, float(x[0]) if x else 0, use, int(x[1]) if len(x) > 1 else 1); g = lambda m: float((m * c).sum(1).mean())
        rows[n] = dict(units=int(c.sum()), share_of_units=float(c.mean()), most_in_a_layer=int(c.sum(1).max()), core_share=[g(use.core(0)), g(use.core(1))], trivia_share=[g(use.share('trivia', 0)), g(use.share('trivia', 1))]); say('%-12s %s' % (n, json.dumps(rows[n])))
    np.savez_compressed('cuts.npz', item=np.array(item), right=np.array([R[i] for i in item], np.int8), names=np.array(list(cuts)), agent=np.array([i for i in sorted(R) if I[i]['suite'] in AGENT], np.int32), **({'mark': np.array([use.mark[i] for i in item], np.uint64)} if use.mark else {}), **{'cut.' + n: np.packbits(c) for n, c in cuts.items()})
    res.update(cuts=rows, judged={s: sum(I[i]['suite'] == s for i in item) for s in SUITES}, digest=hashlib.sha256(b''.join(c.tobytes() for c in cuts.values()) + np.array(item).tobytes()).hexdigest()); say(res['judged'])


# ---- stage 3: the cut models ------------------------------------------------------------------------------------------------------------------------------------------
def arms(a, work, res):
    I, K = load(a['model']); L, U, k = SIZE[a['model']]; C = np.load(a['cuts']); names = [str(n) for n in C['names']]; part, of = map(int, a.get('part', '0/1').split('/')); want = a.get('suites', ','.join(SUITES)).split(','); take = [j for j, i in enumerate(C['item']) if I[int(i)]['suite'] in want][part::of]; chosen = [int(C['item'][j]) for j in take]; was = C['right'][take] == 1
    if a.get('only'): names = a['only'].split(',')
    write_arrays(work / 'cuts.arr', {'cut.' + n: ('U8', np.unpackbits(C['cut.' + n])[:L * U]) for n in names}); T = Texts(work / 'run.arr', K, I, chosen, a['model'])
    r, lines, digest = engine('all texts were read; no row changed before a cut expert was reached', a, work, work / 'run.arr', work / 'cuts.arr'); check('every arm was run', len(lines) == len(names) + 1, len(lines)); t, at, final = T.places(r['rows']); suite = np.array([SUITES.index(I[i]['suite']) for i in chosen])
    if 'mark' in C: first = [mark(r['-.nll'][at[j]:at[j + 1]]) == int(C['mark'][q]) for j, q in enumerate(take)]; check('the whole model gives every text the bits of the first pass, where it was read in another batch', all(first), '%d of %d' % (sum(first), len(first)))
    ok = right(r['-.top'], r['want'], at, final, K); check('the whole model is right where it was right before', (ok == was)[[I[i]['suite'] in EXACT for i in chosen]].all(), int(ok.sum())); rows = {}; keep = {n: right(r[n + '.top'], r['want'], at, final, K) for n in names}
    for n in names:
        same = r[n + '.top'] == r['-.top']; v = rows[n] = {}
        for q, s in enumerate(SUITES):
            m = suite[t] == q; w = ok & (suite == q)
            if m.any(): v[s] = dict(right_before=int(w.sum()), still_right=int((keep[n] & w).sum()), places=int(m.sum()), same_token=int(same[m].sum()), kl=float(r[n + '.kl'][m].mean(dtype=np.float64)))
        say('%-12s' % n, ' | '.join('%s %s' % (s[:8], '%d/%d' % (x['still_right'], x['right_before']) if x['right_before'] else '%.0f%%' % (100 * x['same_token'] / x['places'])) for s, x in v.items()))
    bits = lambda n, j: all(r[n + '.same'][T.start[q]:T.start[q + 1]].all() for q in [T.pre + j, *([T.prefix[T.pre + j]] if T.prefix[T.pre + j] >= 0 else [])]); protected = [(n, j) for n in names for j, i in enumerate(chosen) if (n == 'own-%d' % i) or (n == 'agent' and I[i]['suite'] in AGENT) or (n == 'free' and I[i]['suite'] != 'trivia')]
    if protected: kept = sum(bits(n, j) for n, j in protected); check('every text for which a cut is certified keeps all its bits under this cut', kept == len(protected), '%d of %d' % (kept, len(protected)))
    np.savez_compressed('arms.npz', item=np.array(chosen), right=ok, text=t.astype(np.int32), want=r['want'], final=final, start=T.start, pre=np.array(T.pre), names=np.array(names), **{n + '.' + f: r[n + '.' + f] for n in ['-', *names] for f in ('top', 'nll', 'p', 'lead', 'kl', 'hit', 'mass', 'same') if n + '.' + f in r}, **{n + '.right': v for n, v in keep.items()}); res.update(arms=rows, digest=digest, engine=lines)


# ---- certificates -------------------------------------------------------------------------------------------------------------------------------------------------------------
def certify(a, work, res):
    sys.path.insert(0, str(HERE / 'tools')); import check_cert, make_lean, router
    I, K = load(a['model']); L, E, _ = SIZE[a['model']]; C = np.load(a['cuts']); judged = [int(i) for i in C['item']]; right = dict(zip(judged, C['right'])); common = np.unpackbits(C['cut.agent'])[:L * E].reshape(L, E) if 'cut.agent' in C else None; protected = [i for i in judged if I[i]['suite'] in AGENT] if common is not None and common.any() else []
    every = [int(i) for i in C['agent']] if protected else []; single = [i for s in [*CORE, 'commonsense'] for i in [i for i in judged if I[i]['suite'] == s][:int(a.get('own', 2))]]; T = Texts(work / 'run.arr', K, I, sorted({*every, *protected, *single}), a['model'], 1); r, lines, _ = engine('all texts were read', a, work, work / 'run.arr'); Z = dict(item=np.array(T.chosen), start=T.start, pre=T.pre, prefix=T.prefix, router=r['dump.router'], route=r['route'])
    rows = lambda i: np.r_[tuple(np.arange(T.start[q], T.start[q + 1]) for q in ([T.prefix[T.pre + T.chosen.index(i)]] if T.prefix[T.pre + T.chosen.index(i)] >= 0 else []) + [T.pre + T.chosen.index(i)])]; own = {i: make_lean.own_cut(Z['router'][rows(i)], MARGIN[a['model']]) for i in single}; res['certificates'] = {}
    for arm, cut, items in (('agent', common, protected), ('own', own, single)):
        if not items: continue
        text, table, left = make_lean.certificates(a['model'], arm, cut, Z, items, I); name = make_lean.NAME[a['model']] + arm.capitalize() + '.lean'; Path(name).write_text(text, encoding='utf-8'); ok, info = check_cert.check(text, Z, (lambda i: own[i]) if arm == 'own' else (lambda i: common), say=say); check('cut %s: every text has a certificate' % arm, not left, left); check('cut %s: the certificates agree with the scores, damaged ones do not' % arm, ok, info); res['certificates'][arm] = dict(info, table=table, sha256=hashlib.sha256(text.encode()).hexdigest())
        for t in table: say('%-6s text %4d %-12s %4d tokens %5d experts cut, %.1f%%' % (arm, t['item'], t['kind'], t['tokens'], t['experts_cut'], 100 * t['experts_cut'] / L / E))
    if every:      # lead of the eighth best expert over each expert, smallest value in the text and its prefix, in units of 1/1024, rounded down; not positive: the text uses the expert
        lead = np.stack([(lambda g: (np.sort(g, 2)[:, :, -8, None] - g).min(0))(Z['router'][rows(i)]) for i in every]); np.savez_compressed('leads.npz', item=np.array(every, np.int32), lead=np.clip(np.floor(lead.astype(np.float64) * 1024), -32768, 32767).astype(np.int16)); g = lead.min(0)
        check('all texts of the agent together leave at least the cut `agent`', ((g > MARGIN[a['model']]) >= common).all(), '%d experts stay behind by more than the margin in %d texts' % ((g > MARGIN[a['model']]).sum(), len(every)))
    w = {}      # what a router in BF16 would do with these scores
    for i in single: w = router.add(w, router.weights(Z['router'], own[i], rows(i)))
    res['router'] = dict(ties=router.ties(Z['router']), weights=dict(own=w, **(dict(agent=router.weights(Z['router'], common, np.unique(np.concatenate([rows(i) for i in every])))) if every else {}))); say(json.dumps(res['router']))
    np.savez_compressed('cuts_own.npz', item=np.array(single), right=np.array([right[i] for i in single], np.int8), names=np.array(['own-%d' % i for i in single]), **({'mark': np.array([dict(zip(judged, C['mark']))[i] for i in single], np.uint64)} if 'mark' in C else {}), **{'cut.own-%d' % i: np.packbits(c) for i, c in own.items()})
    few = sorted(single[::7][:int(a.get('keep', 2))]); at, start, prefix, pick = {}, [0], [], []      # the scores of a few texts, with their prefixes in front
    for i in few: q = int(T.prefix[T.pre + T.chosen.index(i)]); q >= 0 and at.setdefault(q, len(at))
    for q in [*at, *(T.pre + T.chosen.index(i) for i in few)]: pick += range(T.start[q], T.start[q + 1]); start.append(len(pick)); prefix.append(at.get(int(T.prefix[q]), -1))
    np.savez_compressed('scores.npz', item=np.array(few), start=np.array(start), pre=np.array(len(at)), prefix=np.array(prefix), router=Z['router'][pick], route=Z['route'][pick]); res.update(digest=hashlib.sha256(Z['router'].tobytes() + Z['route'].tobytes()).hexdigest(), engine=lines)


# ---- comparison with other implementations ---------------------------------------------------------------------------------------------------------------------------------------
def refs(a, work, res):
    Z = np.load(a['refs']); n = len(Z['start']) - 1; lim = LIMITS[a['model']]; write_arrays(work / 'run.arr', dict(tok=('I32', Z['tok']), start=('I64', Z['start']), prefix=('I32', np.full(n, -1)), group=('I32', np.zeros(n)), score=('U8', Z['score']), dump=('U8', np.zeros(n)))); r, lines, digest = engine('all texts were read', a, work, work / 'run.arr'); o = dict(source=str(Z['source']), texts=n, rows=len(Z['tok']), compared=len(r['rows']))
    if 'top' in Z: o['same_top'] = float((r['-.top'] == Z['top']).mean()); check('first choices equal to those of the other implementation', o['same_top'] >= lim['same_top'], o['same_top'])
    if 'lead' in Z: d = np.abs(r['-.lead'].astype(np.float64) - Z['lead']); o['lead_difference'] = dict(median=float(np.median(d)), p99=float(np.quantile(d, .99)), largest=float(d.max()), lead_where_the_choice_differs=[float(x) for x in Z['lead'][r['-.top'] != Z['top']]][:20]); check('leads equal to those of the other implementation', np.median(d) <= lim['lead'], o['lead_difference'])
    if 'route' in Z: q = (r['route'][..., None] == Z['route'][:, :, None, :]).any(-1); o['same_experts'] = float(q.mean()); o['same_experts_by_layer'] = [round(float(x), 4) for x in q.mean((0, 2))]; check('experts equal to those of the other implementation', o['same_experts'] >= lim['same_experts'], o['same_experts'])
    hit = r['-.top'] == r['want']; o.update(nats=float(r['-.nll'].mean(dtype=np.float64)), share=float(hit.mean()))
    if 'nats' in Z: check('likelihood and accuracy of the control text', abs(o['nats'] - Z['nats']) <= lim['nats'] and abs(o['share'] - Z['share']) <= lim['share'], (o['nats'], o['share']))
    res.update(comparison=o, digest=digest, engine=lines); say(json.dumps(o))


# ---- the same text in one piece ------------------------------------------------------------------------------------------------------------------------------------------------------
def pieces(a, work, res):
    """The prefix of a kind of text is read once and its state handed to all texts of the kind. Is that the same as reading each text from the start?"""
    I, K = load(a['model']); G, last = groups(a['model']); tok, start, prefix, score, of, pairs = [], [0], [], [], [], []

    def put(ids, p, s, g): tok.extend(ids); start.append(len(tok)); prefix.append(p); score.extend(s); of.append(g); return len(prefix) - 1
    for s in a.get('suites', ','.join(SUITES)).split(','):
        if s not in K['prefix']: continue
        head = K['prefix'][s]; q = put(head, -1, [0] * len(head), last)      # every text directly behind its prefix, and then the same text in one piece
        for i in [i for i, x in enumerate(I) if x['suite'] == s and x['split'] == 1][:int(a.get('n', 1))]: p, c, _ = K['items'][i]; n = len(p) + len(c); f = len(p) - 1 if c else 0; judged = [int(f <= j < n - 1) for j in range(n)]; pairs.append((i, q, put(p + c, q, judged, G(s, 1)), put(head + p + c, -1, [0] * len(head) + judged, G(s, 1))))
    m = len(prefix); write_arrays(work / 'run.arr', dict(tok=('I32', tok), start=('I64', start), prefix=('I32', prefix), group=('I32', of), score=('U8', score), dump=('U8', [0] * m))); r, lines, digest = engine('all texts were read', a, work, work / 'run.arr'); t = np.searchsorted(np.array(start), r['rows'], 'right') - 1; span = lambda q: np.arange(start[q], start[q + 1]); table = []
    for i, q, u, v in pairs:
        same = all(r['-.' + k][t == u].tobytes() == r['-.' + k][t == v].tobytes() for k in ('top', 'nll', 'p', 'lead')); inside = all(r[k][np.r_[span(q), span(u)]].tobytes() == r[k][span(v)].tobytes() for k in ('route', 'route.w')) if 'route' in r else None      # mixtures: also the experts and their weights in every layer, at every token
        table.append(dict(item=i, kind=I[i]['suite'], tokens=start[v + 1] - start[v], judged_places=int((t == u).sum()), same_numbers=same, same_experts_and_weights=inside)); say(json.dumps(table[-1]))
    good = sum(x['same_numbers'] and x['same_experts_and_weights'] is not False for x in table)
    if a.get('expect') == 'differ': check('control: this engine has a known error, and the comparison notices it', good < len(table), '%d of %d texts differ' % (len(table) - good, len(table)))
    else: check('every text has the same bits behind its prefix and in one piece', table and good == len(table), '%d of %d' % (good, len(table)))
    res.update(texts=table, digest=digest, engine=lines)


def main():
    a = dict(x.split('=', 1) for x in sys.argv[1:]); work = Path(a.get('work', 'work')); work.mkdir(parents=True, exist_ok=True); res = dict(stage=a['stage'], model=a['model'], isa=platform.machine(), args={k: v for k, v in a.items() if k not in ('path', 'work', 'out')}, verdict='FAIL', complete=False)
    try:
        if a['stage'] == 'choose' or build(work, a): dict(base=base, choose=decide, arms=arms, certify=certify, refs=refs, pieces=pieces)[a['stage']](a, work, res); res['complete'] = True
    except Exception as e:      # the reason belongs into the result file
        import traceback; res['error'] = traceback.format_exc()[-1500:]; say('error', repr(e))
    good = res['complete'] and all(c['ok'] for c in checks); res.update(verdict='PASS' if good else 'FAIL', checks=checks, seconds=round(time.time() - T0, 1), peak_gib=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2 ** 20, 2)); Path(a['out']).write_text(json.dumps(res, indent=1) + '\n'); say(res['verdict'], res.get('digest', '')); return not good


if __name__ == '__main__': sys.exit(main())
