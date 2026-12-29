#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Writes what other implementations computed for some texts. probe.py stage=refs compares the engine with it.

  make_refs.py olmoe   model=FOLDER out=refs.npz      runs the published PyTorch code of transformers, layer by layer in binary32; needs torch and transformers
  make_refs.py qwen35  package=FOLDER out=refs.npz    results of a PyTorch run recorded in the companion NVFP4 editing package (10.5281/zenodo.25734298)
  make_refs.py qwen4   routes=routes.npz out=refs.npz     three chats: the replies were written by a GPU engine; the chosen experts were recorded with an earlier CPU program of the lab
  make_refs.py glimmer control=control.txt out=refs.npz   a text of 96 tokens with the likelihood that an earlier verified run gave

Arrays: tok, start, score (1: the first choice behind this token is compared), and as far as known top, lead (first minus second logit), route, nats, share.
"""
import json, lzma, os, sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent.parent


def pack(texts, scored):
    """texts as one array; the last token of a text has no successor and is not scored"""
    start = np.cumsum([0] + [len(t) for t in texts]); score = np.zeros(start[-1], np.uint8)
    for s, (t, q) in enumerate(zip(texts, scored)): score[start[s] + np.array(q, int)] = 1; assert max(q, default=0) < len(t) - 1
    return dict(tok=np.concatenate(texts).astype(np.int32), start=start.astype(np.int64), score=score)


def olmoe(a):
    import torch
    from safetensors import safe_open
    from transformers import OlmoeConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.olmoe import modeling_olmoe as M
    torch.set_num_threads(1); torch.set_grad_enabled(False); d = Path(a['model']); c = OlmoeConfig.from_pretrained(d); c._attn_implementation = 'eager'; files = [safe_open(f, 'pt') for f in sorted(d.glob('*.safetensors'))]; at = {k: f for f in files for k in f.keys()}; get = lambda k: at[k].get_tensor(k).float()
    I = json.loads(((HERE / 'data/suite.json').read_bytes() if (HERE / 'data/suite.json').is_file() else lzma.decompress((HERE / 'data/suite.json.xz').read_bytes())).decode('utf-8'))['items']; K = json.loads(lzma.decompress((HERE / 'data/tok_olmoe.json.xz').read_bytes())); chosen = {}
    for i, x in enumerate(I):
        if x['split'] == 0 and len(chosen.setdefault(x['suite'], [])) < 2: chosen[x['suite']].append(i)
    texts = [np.array(K['prefix'].get(I[i]['suite'], []) + K['items'][i][0] + K['items'][i][1]) for v in chosen.values() for i in v]; H = [torch.nn.functional.embedding(torch.tensor(t)[None], get('model.embed_tokens.weight')) for t in texts]; rot = M.OlmoeRotaryEmbedding(c); routes = [[] for _ in texts]; tops, leads = [], []
    for l in range(c.num_hidden_layers):
        with torch.device('meta'): layer = M.OlmoeDecoderLayer(c, l)
        P = 'model.layers.%d.' % l; sd = {k: get(P + k) for k in [n for n, _ in layer.named_parameters()] if P + k in at}; E = lambda n: torch.stack([get(P + 'mlp.experts.%d.%s_proj.weight' % (e, n)) for e in range(c.num_experts)])
        sd['mlp.experts.gate_up_proj'] = torch.cat([E('gate'), E('up')], 1); sd['mlp.experts.down_proj'] = E('down'); layer.load_state_dict(sd, strict=True, assign=True); layer.eval(); got = []; layer.mlp.gate.register_forward_hook(lambda m, i, o: got.append(o[2]))
        for s, h in enumerate(H): pos = torch.arange(h.shape[1])[None]; mask = create_causal_mask(config=c, inputs_embeds=h, attention_mask=None, past_key_values=None, position_ids=pos); H[s] = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=rot(h, pos)); routes[s].append(got.pop().numpy().astype(np.uint8))
        print('layer', l, flush=True)
    norm = M.OlmoeRMSNorm(c.hidden_size, eps=c.rms_norm_eps); norm.weight.data = get('model.norm.weight'); head = get('lm_head.weight')
    for h in H: v, i = torch.topk((norm(h)[0, :-1] @ head.T), 2); tops.append(i[:, 0].numpy()); leads.append((v[:, 0] - v[:, 1]).numpy())
    return dict(pack(texts, [range(len(t) - 1) for t in texts]), top=np.concatenate(tops).astype(np.int32), lead=np.concatenate(leads).astype(np.float32), route=np.concatenate([np.stack(r, 1) for r in routes]), source=np.array('transformers %s, torch %s, binary32' % (__import__('transformers').__version__, torch.__version__)))


def qwen35(a):
    d = Path(a['package']); f = json.loads((d / 'src/data/facts.json').read_text()); o = json.loads((d / 'results/x86_64_eval_a.json').read_text())['parts']['eval']['results']; ids = [f['pool'][i]['ids'] for i in f['retain']]; n = len(ids); assert o['kinds']['retain'] == n and len(o['nets']['original']['top']) == 650 + n
    top, lead = (np.array(o['nets']['original'][k][-n:])[:150] for k in ('top', 'lead')); ids = ids[:150]
    return dict(pack([np.array(t + [int(w)]) for t, w in zip(ids, top)], [[len(t) - 1] for t in ids]), top=top.astype(np.int32), lead=lead.astype(np.float32), source=np.array('companion NVFP4 editing release (10.5281/zenodo.25734298), PyTorch in binary32, retain prompts, unedited network'))


def qwen4(a):
    z = np.load(a['routes']); ks = [int(k) for k in a.get('texts', '12,20,28').split(',')]; T = [z['tok.%d' % k] for k in ks]; own = [z['own.%d' % k] for k in ks]; q = [[i for i in range(len(t) - 1) if w[i + 1]] for t, w in zip(T, own)]
    return dict(pack(T, q), route=np.concatenate([z['route.%d' % k] for k in ks]), source=np.array('chats %s: replies written by a GPU engine (share: how many of their tokens are the first choice here), experts recorded with an earlier CPU program of the lab' % ks))


def glimmer(a): t = np.array([int(x) for x in Path(a['control']).read_text().split()]); return dict(pack([t], [range(8, len(t) - 1)]), nats=np.array(2.1248), share=np.array(.4713), source=np.array('control text of an earlier verified run'))


if __name__ == '__main__':
    m = sys.argv[1]; a = dict(x.split('=', 1) for x in sys.argv[2:]); r = dict(olmoe=olmoe, qwen35=qwen35, qwen4=qwen4, glimmer=glimmer)[m](a); np.savez_compressed(a['out'], **r); print(m, {k: v.shape for k, v in r.items()}, str(r['source']))
