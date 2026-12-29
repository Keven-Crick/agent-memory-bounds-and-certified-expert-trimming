**What the whole models know.** Right answers of all texts read.

| Model | Type | Layers x units | Facts | Same facts from a source | Tool calls | Results of sums | Commonsense | Everyday facts |
|---|---|---|---|---|---|---|---|---|
| OLMoE-1B-7B | mixture | 16 x 64 | 287/800 | 272/286 | 44/60 | 41/60 | 67/120 | 31/40 |
| Qwen3.5-2B | dense | 24 x 6144 | 152/800 | 152/152 | 21/60 | 46/60 | 76/120 | 29/40 |
| Qwen4-35B-A3B | mixture | 40 x 256 | 265/600 | 265/265 | 39/40 | 40/40 | 49/60 | 27/40 |
| Muse-Glimmer-1.5-30B | dense | 52 x 19968 | 72/201 | 72/72 | 16/16 | 14/14 | 28/35 | 13/14 |

**OLMoE-1B-7B.** Share of the answers that are still right, and of the tokens with the same first choice, in percent; for agent work the mean over its kinds. Whole texts unchanged: the first choice is the same at every token of the reference text. Extra loss: how much worse the reference text of agent work is predicted, in nats for each token (whole model: 1.12). Texts judged, and how many of them the whole model answers right: trivia 100 (100 right), lookup 60 (60 right), reasoning 20 (15 right), toolcall 20 (14 right), code 20, planning 16, chat 20, commonsense 35 (35 right), common 13 (13 right), prose 7.

| Cut | Units cut | Trivia output taken | Core output taken | Facts | From a source | Tool calls | Sums | Commonsense | Everyday facts | Same token, agent work | Whole texts unchanged, agent work | Extra loss, agent work | Same token, prose |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `trivia-3` | 3.0 | 10.9 | 2.0 | 52 | 100 | 93 | 100 | 89 | 100 | 97.7 (97.0-98.4) | 59 of 96 | +0.009 | 91.3 |
| `trivia-10` | 10.0 | 26.7 | 6.5 | 20 | 100 | 86 | 100 | 83 | 100 | 94.9 (93.7-95.9) | 45 of 96 | +0.044 | 82.5 |
| `trivia-20` | 20.0 | 45.8 | 14.7 | 0 | 97 | 64 | 100 | 66 | 92 | 90.1 (88.8-91.4) | 25 of 96 | +0.089 | 73.3 |
| `skill-10` | 10.0 | 0.8 | 19.6 | 90 | 100 | 50 | 93 | 83 | 92 | 78.8 (76.3-81.2) | 11 of 96 | +0.511 | 81.7 |
| `idle-10` | 10.0 | 1.7 | 1.8 | 92 | 98 | 93 | 100 | 91 | 100 | 94.6 (93.5-95.7) | 43 of 96 | +0.011 | 87.4 |
| `idle-20` | 20.0 | 6.5 | 5.3 | 79 | 98 | 93 | 100 | 77 | 100 | 92.9 (91.7-94.1) | 39 of 96 | +0.039 | 79.8 |
| `idle-40` | 40.0 | 21.5 | 15.8 | 46 | 100 | 100 | 100 | 66 | 92 | 86.6 (84.8-88.4) | 28 of 96 | +0.222 | 63.8 |
| `random-10` | 10.0 | 11.6 | 10.8 | 75 | 100 | 71 | 93 | 86 | 100 | 88.1 (86.5-89.6) | 18 of 96 | +0.094 | 83.8 |
| `oracle-10` | 10.0 | 26.7 | 6.4 | 20 | 100 | 86 | 100 | 80 | 100 | 94.6 (93.6-95.6) | 42 of 96 | +0.037 | 81.8 |

**Qwen3.5-2B.** Share of the answers that are still right, and of the tokens with the same first choice, in percent; for agent work the mean over its kinds. Whole texts unchanged: the first choice is the same at every token of the reference text. Extra loss: how much worse the reference text of agent work is predicted, in nats for each token (whole model: 1.12). Texts judged, and how many of them the whole model answers right: trivia 72 (72 right), lookup 60 (60 right), reasoning 20 (19 right), toolcall 8 (1 right), code 2, planning 4, chat 2, commonsense 39 (39 right), common 13 (13 right), prose 1.

| Cut | Units cut | Trivia output taken | Core output taken | Facts | From a source | Tool calls | Sums | Commonsense | Everyday facts | Same token, agent work | Whole texts unchanged, agent work | Extra loss, agent work | Same token, prose |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `trivia-3` | 3.0 | 6.5 | 3.2 | 35 | 100 | 1 of 1 | 100 | 62 | 92 | 90.2 (85.7-94.3) | 7 of 36 | +0.114 | 85.9 |
| `trivia-10` | 10.0 | 16.3 | 10.1 | 7 | 95 | 0 of 1 | 95 | 28 | 77 | 84.9 (80.2-89.2) | 5 of 36 | +0.232 | 80.8 |
| `trivia-20` | 20.0 | 28.4 | 19.8 | 1 | 90 | 0 of 1 | 95 | 21 | 54 | 80.7 (76.3-84.8) | 0 of 36 | +0.436 | 65.7 |
| `skill-10` | 10.0 | 6.5 | 10.8 | 94 | 100 | 0 of 1 | 100 | 72 | 62 | 77.6 (74.6-80.6) | 0 of 36 | +0.436 | 56.6 |
| `idle-10` | 10.0 | 6.0 | 6.0 | 88 | 100 | 0 of 1 | 100 | 87 | 85 | 89.1 (85.7-92.3) | 8 of 36 | +0.116 | 73.7 |
| `idle-20` | 20.0 | 13.1 | 13.2 | 69 | 100 | 0 of 1 | 100 | 82 | 62 | 85.1 (81.6-88.3) | 5 of 36 | +0.272 | 55.6 |
| `idle-40` | 40.0 | 29.5 | 29.4 | 38 | 100 | 0 of 1 | 100 | 59 | 62 | 77.0 (72.2-80.6) | 2 of 36 | +0.622 | 42.4 |
| `random-10` | 10.0 | 10.0 | 10.0 | 64 | 100 | 0 of 1 | 95 | 77 | 85 | 88.3 (84.9-91.3) | 3 of 36 | +0.201 | 69.7 |
| `oracle-10` | 10.0 | 16.3 | 10.0 | 18 | 95 | 0 of 1 | 100 | 41 | 77 | 87.5 (84.1-90.9) | 6 of 36 | +0.239 | 77.8 |

**Qwen4-35B-A3B.** Share of the answers that are still right, and of the tokens with the same first choice, in percent; for agent work the mean over its kinds. Whole texts unchanged: the first choice is the same at every token of the reference text. Extra loss: how much worse the reference text of agent work is predicted, in nats for each token (whole model: 0.86). Texts judged, and how many of them the whole model answers right: trivia 100 (100 right), lookup 40 (40 right), reasoning 10 (10 right), toolcall 10 (9 right), code 10, planning 10, chat 10, commonsense 20 (20 right), common 12 (12 right), prose 5.

| Cut | Units cut | Trivia output taken | Core output taken | Facts | From a source | Tool calls | Sums | Commonsense | Everyday facts | Same token, agent work | Whole texts unchanged, agent work | Extra loss, agent work | Same token, prose |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `trivia-1` | 1.0 | 13.1 | 1.4 | 51 | 100 | 9 of 9 | 100 | 100 | 100 | 97.4 (96.4-98.2) | 26 of 50 | +0.006 | 83.4 |
| `trivia-3` | 3.0 | 29.7 | 4.5 | 36 | 98 | 9 of 9 | 100 | 100 | 100 | 94.9 (93.6-96.1) | 19 of 50 | +0.005 | 80.2 |
| `trivia-10` | 10.0 | 64.7 | 15.8 | 8 | 100 | 9 of 9 | 100 | 90 | 83 | 91.0 (89.0-92.6) | 14 of 50 | -0.019 | 71.3 |
| `skill-10` | 10.0 | 0.3 | 24.6 | 99 | 100 | 7 of 9 | 100 | 90 | 75 | 82.8 (79.6-85.3) | 7 of 50 | +0.336 | 82.7 |
| `idle-40` | 40.0 | 4.2 | 5.7 | 88 | 100 | 9 of 9 | 100 | 95 | 100 | 93.5 (92.1-95.0) | 20 of 50 | -0.008 | 76.1 |
| `idle-60` | 60.0 | 11.8 | 16.1 | 72 | 100 | 9 of 9 | 100 | 95 | 67 | 86.8 (84.6-88.7) | 14 of 50 | +0.090 | 66.0 |
| `random-10` | 10.0 | 9.4 | 10.2 | 74 | 100 | 9 of 9 | 100 | 95 | 92 | 92.3 (90.5-93.7) | 12 of 50 | +0.003 | 83.8 |
| `agent` | 6.0 | 0.0 | 0.9 | 100 | 100 | 9 of 9 | 100 | 100 | 100 | 97.9 (97.2-98.5) | 29 of 50 | +0.008 | 93.1 |

**Muse-Glimmer-1.5-30B.** Share of the answers that are still right, and of the tokens with the same first choice, in percent; for agent work the mean over its kinds. Whole texts unchanged: the first choice is the same at every token of the reference text. Extra loss: how much worse the reference text of agent work is predicted, in nats for each token (whole model: 0.77). Texts judged, and how many of them the whole model answers right: trivia 58 (58 right), lookup 40 (40 right), reasoning 10 (10 right), toolcall 10 (10 right), code 10, planning 10, chat 10, commonsense 20 (20 right), common 9 (9 right), prose 5.

| Cut | Units cut | Trivia output taken | Core output taken | Facts | From a source | Tool calls | Sums | Commonsense | Everyday facts | Same token, agent work | Whole texts unchanged, agent work | Extra loss, agent work | Same token, prose |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `trivia-1` | 1.0 | 3.5 | 1.3 | 47 | 100 | 100 | 100 | 95 | 9 of 9 | 95.4 (94.5-96.3) | 19 of 50 | +0.022 | 90.2 |
| `trivia-3` | 3.0 | 7.3 | 3.6 | 36 | 100 | 100 | 100 | 100 | 9 of 9 | 92.4 (90.6-94.0) | 17 of 50 | +0.054 | 78.7 |
| `trivia-10` | 10.0 | 17.4 | 10.7 | 9 | 100 | 100 | 100 | 80 | 8 of 9 | 87.0 (84.9-88.9) | 15 of 50 | +0.148 | 65.5 |
| `random-10` | 10.0 | 10.0 | 10.0 | 69 | 100 | 100 | 80 | 90 | 8 of 9 | 90.9 (89.2-92.5) | 15 of 50 | +0.098 | 76.5 |

**Which facts are lost?** Known facts that are still recalled, by what is asked for.

| Model | Asked for | Known | `trivia-1` | `trivia-3` | `trivia-10` | `random-10` |
|---|---|---|---|---|---|---|
| OLMoE-1B-7B | capitals | 41 | - | 36 | 19 | 38 |
| OLMoE-1B-7B | credits of films and music | 33 | - | 6 | 0 | 13 |
| OLMoE-1B-7B | authors | 13 | - | 5 | 0 | 12 |
| OLMoE-1B-7B | parents | 11 | - | 4 | 0 | 10 |
| OLMoE-1B-7B | other | 2 | - | 1 | 1 | 2 |
| Qwen3.5-2B | capitals | 52 | - | 24 | 4 | 42 |
| Qwen3.5-2B | credits of films and music | 9 | - | 0 | 0 | 0 |
| Qwen3.5-2B | authors | 5 | - | 0 | 0 | 1 |
| Qwen3.5-2B | parents | 3 | - | 0 | 0 | 1 |
| Qwen3.5-2B | other | 3 | - | 1 | 1 | 2 |
| Qwen4-35B-A3B | capitals | 33 | 31 | 32 | 8 | 31 |
| Qwen4-35B-A3B | credits of films and music | 40 | 4 | 0 | 0 | 25 |
| Qwen4-35B-A3B | authors | 10 | 6 | 1 | 0 | 7 |
| Qwen4-35B-A3B | parents | 15 | 8 | 3 | 0 | 10 |
| Qwen4-35B-A3B | other | 2 | 2 | 0 | 0 | 1 |
| Muse-Glimmer-1.5-30B | capitals | 24 | 22 | 16 | 5 | 21 |
| Muse-Glimmer-1.5-30B | credits of films and music | 20 | 0 | 0 | 0 | 9 |
| Muse-Glimmer-1.5-30B | authors | 6 | 2 | 2 | 0 | 4 |
| Muse-Glimmer-1.5-30B | parents | 7 | 2 | 2 | 0 | 5 |
| Muse-Glimmer-1.5-30B | other | 1 | 1 | 1 | 0 | 1 |

**Are the lost facts only the less certain ones?** The same count for the facts that the whole model is sure of: it gives the first token of the answer more than 90 %.

| Model | Asked for | Known and sure | `trivia-1` | `trivia-3` | `trivia-10` | `random-10` |
|---|---|---|---|---|---|---|
| OLMoE-1B-7B | capitals | 29 | - | 27 | 15 | 28 |
| OLMoE-1B-7B | credits of films and music | 9 | - | 2 | 0 | 8 |
| OLMoE-1B-7B | authors | 8 | - | 3 | 0 | 8 |
| OLMoE-1B-7B | parents | 3 | - | 2 | 0 | 3 |
| Qwen3.5-2B | capitals | 28 | - | 15 | 2 | 26 |
| Qwen3.5-2B | credits of films and music | 1 | - | 0 | 0 | 0 |
| Qwen3.5-2B | authors | 1 | - | 0 | 0 | 1 |
| Qwen4-35B-A3B | capitals | 30 | 30 | 30 | 7 | 29 |
| Qwen4-35B-A3B | credits of films and music | 27 | 3 | 0 | 0 | 20 |
| Qwen4-35B-A3B | authors | 8 | 5 | 0 | 0 | 5 |
| Qwen4-35B-A3B | parents | 13 | 8 | 3 | 0 | 9 |
| Qwen4-35B-A3B | other | 1 | 1 | 0 | 0 | 1 |
| Muse-Glimmer-1.5-30B | capitals | 19 | 19 | 16 | 5 | 17 |
| Muse-Glimmer-1.5-30B | credits of films and music | 10 | 0 | 0 | 0 | 6 |
| Muse-Glimmer-1.5-30B | authors | 4 | 2 | 2 | 0 | 4 |
| Muse-Glimmer-1.5-30B | parents | 5 | 2 | 2 | 0 | 4 |
| Muse-Glimmer-1.5-30B | other | 1 | 1 | 1 | 0 | 1 |

**The price of forgetting.** Where a rule has made a model forget half of the facts that it knew: tokens in agent work with another first choice, answers that it no longer reads from a source and lost answers to commonsense questions (these had no part in the choice), in percent, and the extra loss on the reference text of agent work, in nats for each token (linear between neighbouring cuts, 95 % intervals over texts).

| Model | Type | Rule | Half of the facts are gone with | Other first choice in agent work | Lost from a source | Commonsense lost | Extra loss |
|---|---|---|---|---|---|---|---|
| OLMoE-1B-7B | mixture | `trivia` | `trivia-10` at most | 2.5 (1.7-3.5) | 0.0 (0.0-0.0) | 11.8 (2.8-21.9) | 0.011 (0.003-0.025) |
| OLMoE-1B-7B | mixture | `idle` | `idle-40` at most | 12.6 (10.5-14.5) | 0.2 (0.0-1.4) | 32.9 (18.4-46.1) | 0.200 (0.140-0.254) |
| OLMoE-1B-7B | mixture | `random` | not reached, at most 25 % forgotten | - | - | - | - |
| Qwen3.5-2B | dense | `trivia` | `trivia-3` at most | 7.5 (4.3-11.5) | 0.0 (0.0-0.0) | 29.5 (17.7-44.0) | 0.087 (0.025-0.156) |
| Qwen3.5-2B | dense | `idle` | `idle-40` at most | 19.8 (16.0-24.5) | 0.0 (0.0-0.0) | 32.0 (19.8-47.3) | 0.485 (0.360-0.639) |
| Qwen3.5-2B | dense | `random` | not reached, at most 36 % forgotten | - | - | - | - |
| Qwen4-35B-A3B | mixture | `trivia` | `trivia-3` at most | 2.8 (1.9-4.5) | 0.2 (0.0-2.6) | 0.0 (0.0-0.0) | 0.006 (-0.008-0.022) |
| Qwen4-35B-A3B | mixture | `idle` | not reached, at most 28 % forgotten | - | - | - | - |
| Qwen4-35B-A3B | mixture | `random` | not reached, at most 26 % forgotten | - | - | - | - |
| Muse-Glimmer-1.5-30B | dense | `trivia` | `trivia-1` at most | 4.3 (3.1-6.7) | 0.0 (0.0-0.0) | 4.7 (0.0-14.5) | 0.020 (0.008-0.052) |
| Muse-Glimmer-1.5-30B | dense | `random` | not reached, at most 31 % forgotten | - | - | - | - |

**The same facts, from memory and from a source.** Facts that the whole model answers right both ways. The last column is an exact sign test of columns 4 and 5.

| Model | Cut | Both still right | Forgotten, but read from the source | Known, but not read from the source | Both wrong | p |
|---|---|---|---|---|---|---|
| OLMoE-1B-7B | `trivia-3` | 30 of 60 | 30 | 0 | 0 | 1.9e-09 |
| OLMoE-1B-7B | `trivia-10` | 10 of 60 | 50 | 0 | 0 | 1.8e-15 |
| OLMoE-1B-7B | `trivia-20` | 0 of 60 | 58 | 0 | 2 | 6.9e-18 |
| OLMoE-1B-7B | `skill-10` | 54 of 60 | 6 | 0 | 0 | 0.031 |
| OLMoE-1B-7B | `idle-10` | 53 of 60 | 6 | 1 | 0 | 0.12 |
| OLMoE-1B-7B | `idle-20` | 43 of 60 | 16 | 1 | 0 | 0.00027 |
| OLMoE-1B-7B | `idle-40` | 24 of 60 | 36 | 0 | 0 | 2.9e-11 |
| OLMoE-1B-7B | `random-10` | 46 of 60 | 14 | 0 | 0 | 0.00012 |
| OLMoE-1B-7B | `oracle-10` | 10 of 60 | 50 | 0 | 0 | 1.8e-15 |
| Qwen3.5-2B | `trivia-3` | 23 of 60 | 37 | 0 | 0 | 1.5e-11 |
| Qwen3.5-2B | `trivia-10` | 2 of 60 | 55 | 1 | 2 | 1.6e-15 |
| Qwen3.5-2B | `trivia-20` | 0 of 60 | 54 | 0 | 6 | 1.1e-16 |
| Qwen3.5-2B | `skill-10` | 57 of 60 | 3 | 0 | 0 | 0.25 |
| Qwen3.5-2B | `idle-10` | 52 of 60 | 8 | 0 | 0 | 0.0078 |
| Qwen3.5-2B | `idle-20` | 41 of 60 | 19 | 0 | 0 | 3.8e-06 |
| Qwen3.5-2B | `idle-40` | 23 of 60 | 37 | 0 | 0 | 1.5e-11 |
| Qwen3.5-2B | `random-10` | 39 of 60 | 21 | 0 | 0 | 9.5e-07 |
| Qwen3.5-2B | `oracle-10` | 10 of 60 | 47 | 1 | 2 | 3.5e-13 |
| Qwen4-35B-A3B | `trivia-1` | 21 of 40 | 19 | 0 | 0 | 3.8e-06 |
| Qwen4-35B-A3B | `trivia-3` | 15 of 40 | 24 | 1 | 0 | 1.5e-06 |
| Qwen4-35B-A3B | `trivia-10` | 3 of 40 | 37 | 0 | 0 | 1.5e-11 |
| Qwen4-35B-A3B | `skill-10` | 40 of 40 | 0 | 0 | 0 | 1 |
| Qwen4-35B-A3B | `idle-40` | 33 of 40 | 7 | 0 | 0 | 0.016 |
| Qwen4-35B-A3B | `idle-60` | 27 of 40 | 13 | 0 | 0 | 0.00024 |
| Qwen4-35B-A3B | `random-10` | 29 of 40 | 11 | 0 | 0 | 0.00098 |
| Qwen4-35B-A3B | `agent` | 40 of 40 | 0 | 0 | 0 | 1 |
| Muse-Glimmer-1.5-30B | `trivia-1` | 18 of 40 | 22 | 0 | 0 | 4.8e-07 |
| Muse-Glimmer-1.5-30B | `trivia-3` | 14 of 40 | 26 | 0 | 0 | 3e-08 |
| Muse-Glimmer-1.5-30B | `trivia-10` | 2 of 40 | 38 | 0 | 0 | 7.3e-12 |
| Muse-Glimmer-1.5-30B | `random-10` | 29 of 40 | 11 | 0 | 0 | 0.00098 |

**Where are the cut experts used?** Part of all choices of experts that fall on the experts of a cut, in percent, by the words of a question and by the kind of text.

| Words | OLMoE-1B-7B, `trivia-1` | OLMoE-1B-7B, `trivia-3` | OLMoE-1B-7B, `trivia-10` | Qwen4-35B-A3B, `trivia-1` | Qwen4-35B-A3B, `trivia-3` | Qwen4-35B-A3B, `trivia-10` |
|---|---|---|---|---|---|---|
| trivia, name asked about | 3.2 | 11.7 | 30.4 | 10.9 | 27.1 | 60.3 |
| trivia, other words | 3.1 | 7.0 | 18.1 | 11.9 | 25.9 | 58.3 |
| trivia, answer | 3.0 | 11.6 | 30.8 | 8.0 | 24.5 | 57.4 |
| lookup, name asked about | 2.8 | 10.3 | 27.6 | 6.5 | 18.4 | 48.9 |
| lookup, other words | 1.9 | 4.5 | 13.9 | 4.8 | 13.1 | 38.8 |
| lookup, answer | 2.3 | 9.5 | 26.5 | 3.5 | 13.2 | 39.8 |
| lookup, search result | 2.2 | 7.1 | 20.5 | 6.3 | 18.0 | 44.7 |
| reasoning | 0.2 | 1.0 | 4.7 | 0.5 | 2.0 | 10.2 |
| toolcall | 0.3 | 1.2 | 5.3 | 0.4 | 1.9 | 10.3 |
| code | 0.2 | 0.8 | 3.8 | 0.5 | 1.4 | 7.1 |
| planning | 0.1 | 0.9 | 4.2 | 0.2 | 1.5 | 10.4 |
| chat | 0.7 | 2.0 | 6.6 | 1.8 | 4.7 | 15.3 |
| commonsense | 0.5 | 1.7 | 7.1 | 1.0 | 3.4 | 18.1 |
| common | 0.8 | 2.1 | 8.2 | 2.0 | 5.0 | 20.9 |
| prose | 1.5 | 3.6 | 10.9 | 4.6 | 10.0 | 24.2 |

**Use.** The most trivia output that any choice of units can take, in percent of a layer, when it takes the given part of the core output. In brackets what a choice by the other half of the texts takes.

| Model | 1% of core | 2% of core | 5% of core | 10% of core | 20% of core | 30% of core |
|---|---|---|---|---|---|---|
| OLMoE-1B-7B | 6 (6) | 11 (11) | 22 (22) | 36 (36) | 55 (55) | 70 (70) |
| Qwen3.5-2B | 3 (3) | 5 (5) | 9 (9) | 16 (16) | 29 (29) | 40 (40) |
| Qwen4-35B-A3B | 10 (10) | 17 (17) | 32 (32) | 51 (50) | 74 (73) | 87 (87) |
| Muse-Glimmer-1.5-30B | 3 (3) | 5 (5) | 10 (10) | 17 (16) | 29 (29) | 40 (40) |

**The floor.** The least part of the core output, in percent, that any choice of units takes when it takes at least a quarter or half of the trivia output (Lean: `floor_of_gain`; evaluated here with integers).

| Model | A quarter | Half |
|---|---|---|
| OLMoE-1B-7B | 5.83 | 16.87 |
| Qwen3.5-2B | 16.89 | 39.50 |
| Qwen4-35B-A3B | 3.40 | 9.78 |
| Muse-Glimmer-1.5-30B | 16.57 | 39.21 |

**The floor, counted in the same way for all models.** For Glimmer the use was added up over all tokens of agent work, for the others kind by kind. Here all models are counted like Glimmer, in the mix of texts that it has read (lookup 1624, reasoning 976, toolcall 474, code 1016, planning 350, chat 679 tokens). Look-ups have the form of the trivia questions, so the floor is also given without them. Half of the trivia output, in percent.

| Model | Type | As above | Same mix | Same mix without look-ups |
|---|---|---|---|---|
| OLMoE-1B-7B | mixture | 16.9 | 20.6 | 10.4 |
| Qwen3.5-2B | dense | 39.5 | 40.0 | 38.2 |
| Qwen4-35B-A3B | mixture | 9.8 | 13.0 | 4.3 |
| Muse-Glimmer-1.5-30B | dense | 39.2 | 39.2 | 37.5 |

**Does an exact cut stay exact on new texts?** Cut are all experts that no text of the first half uses; the texts of the second half are new. "Agent" means tool calls, plans and look-ups.

| Model | Chosen on | Experts cut | New texts without a change | New tokens that would have used a cut expert |
|---|---|---|---|---|
| OLMoE-1B-7B | agent, 197 texts | 0.0% | nothing to cut | 0 of 6007 |
| OLMoE-1B-7B | all but trivia, 375 texts | 0.0% | nothing to cut | 0 of 18391 |
| Qwen4-35B-A3B | agent, 167 texts | 8.8% | 84 of 170 | 246 of 5458 |
| Qwen4-35B-A3B | all but trivia, 285 texts | 1.9% | 245 of 287 | 74 of 13525 |

**One exact cut for each kind of agent work, or one for all?** OLMoE-1B-7B with 1024 experts. Experts that no token has used: after all tokens read, and after the same number of tokens for each kind (median over 20 orders). Then a cut of the experts that one half of the texts never uses, tried on the other half.

| Kind | Tokens | Never used | Never used after 1039 tokens | Cut chosen on one half | New texts without a change | New tokens that need a cut expert |
|---|---|---|---|---|---|---|
| lookup | 8735 | 7 | 36 | 11 | 132 of 135 | 0.2% |
| reasoning | 5386 | 4 | 14 | 8 | 25 of 30 | 0.6% |
| toolcall | 2696 | 16 | 20 | 36 | 2 of 30 | 8.6% |
| code | 7521 | 9 | 46 | 10 | 28 of 30 | 0.1% |
| planning | 1039 | 13 | 13 | 17 | 12 of 16 | 2.4% |
| chat | 4348 | 0 | 0 | 0 | 30 of 30 | 0.0% |
| all | 29725 | 0 | 2 | 0 | 271 of 271 | 0.0% |

**One exact cut for each kind of agent work, or one for all?** Qwen4-35B-A3B with 10240 experts. Experts that no token has used: after all tokens read, and after the same number of tokens for each kind (median over 20 orders). Then a cut of the experts that one half of the texts never uses, tried on the other half.

| Kind | Tokens | Never used | Never used after 996 tokens | Cut chosen on one half | New texts without a change | New tokens that need a cut expert |
|---|---|---|---|---|---|---|
| lookup | 7901 | 2661 | 4280 | 3318 | 8 of 134 | 16.8% |
| reasoning | 4162 | 1897 | 2982 | 2432 | 0 of 20 | 45.7% |
| toolcall | 1814 | 2208 | 2543 | 2829 | 0 of 20 | 60.8% |
| code | 4698 | 1135 | 2286 | 1506 | 0 of 20 | 25.8% |
| planning | 996 | 3368 | 3368 | 4109 | 0 of 16 | 80.8% |
| chat | 2812 | 794 | 1682 | 1096 | 0 of 20 | 55.3% |
| all | 22383 | 186 | 1221 | 232 | 175 of 230 | 1.1% |

**How often does a new text of the agent break an exact cut?** Qwen4-35B-A3B, tool calls, plans and look-ups. Cut are the experts that stay behind the chosen ones by at least the given distance in all texts that the cut is made for.

| Distance | Cut made on the first half | New texts that break it | 95% interval | Cut made for all 337 texts | Each text against the cut for all others |
|---|---|---|---|---|---|
| 0.001 | 10.8% | 99 of 170 | 50.7 to 65.4% | 8.8% | 107 of 337 (31.8%) |
| 0.016 | 10.1% | 87 of 170 | 43.7 to 58.6% | 8.1% | 93 of 337 (27.6%) |
| 0.062 | 8.3% | 59 of 170 | 28.0 to 42.1% | 6.7% | 43 of 337 (12.8%) |
| 0.125 | 6.2% | 41 of 170 | 18.3 to 31.1% | 4.9% | 21 of 337 (6.2%) |
| 0.250 | 3.9% | 10 of 170 | 3.2 to 10.5% | 3.1% | 7 of 337 (2.1%) |
| 0.500 | 1.5% | 0 of 170 | 0.0 to 2.2% | 1.2% | 0 of 337 (0.0%) |
| 0.750 | 0.7% | 0 of 170 | 0.0 to 2.2% | 0.5% | 0 of 337 (0.0%) |
| 1.000 | 0.2% | 0 of 170 | 0.0 to 2.2% | 0.1% | 0 of 337 (0.0%) |
| 1.500 | 0.0% | 0 of 170 | 0.0 to 2.2% | 0.0% | 0 of 337 (0.0%) |
| 2.000 | 0.0% | 0 of 170 | 0.0 to 2.2% | 0.0% | 0 of 337 (0.0%) |

**Certified texts.** One cut for each text, and where a common cut exists, one for all texts of the agent.

| Model | Cut for | Texts | Tokens | Experts cut | Smallest lead / slack | Texts with a changed bit | The same cuts on the other texts: first choice the same |
|---|---|---|---|---|---|---|---|
| OLMoE-1B-7B | the text itself | 14 | 2080 | 2.1 to 15.0% | 0.0159 / 0.0137 | 0 of 14 | 89 to 98% |
| Qwen4-35B-A3B | all of them | 60 | 7507 | 6.0% | 0.0480 / 0.0449 | 0 of 60 | - |
| Qwen4-35B-A3B | the text itself | 14 | 2054 | 31.6 to 52.8% | 0.0469 / 0.0449 | 0 of 14 | 71 to 85% |

**The same experts in other data.** Part of the cost of taking experts out of a layer that the experts of each cut carry, in percent, mean over the layers. The costs are estimates by MouseWurX (Hugging Face, commit 5e9fbfc6) for a variant of Qwen4-35B-A3B on 393216 tokens of 31 kinds of text; `plain` is WikiText.

| Text | `trivia-3` | `trivia-10` | `skill-10` | `random-10` | `idle-40` |
|---|---|---|---|---|---|
| plain | 16.6 | 36.3 | 6.3 | 9.4 | 16.3 |
| latin_text | 4.8 | 19.2 | 6.6 | 11.2 | 7.0 |
| medical | 1.6 | 11.8 | 7.0 | 10.4 | 8.4 |
| web | 1.6 | 11.3 | 17.7 | 9.5 | 8.2 |
| code_facts | 0.8 | 11.1 | 11.7 | 11.3 | 9.0 |
| code_html | 1.0 | 9.8 | 13.2 | 8.8 | 17.5 |
| grad_science | 0.9 | 9.7 | 11.5 | 9.4 | 7.3 |
| hard_coding | 0.6 | 9.7 | 14.8 | 7.4 | 5.1 |
| mail | 1.1 | 9.5 | 12.1 | 10.6 | 6.6 |
| code_rust | 0.6 | 9.3 | 10.7 | 8.2 | 8.9 |
| office_questions | 0.6 | 8.8 | 17.1 | 9.8 | 6.2 |
| detection | 1.0 | 8.4 | 13.8 | 9.1 | 13.2 |
| office | 1.2 | 8.1 | 10.3 | 8.5 | 7.4 |
| code_python | 0.9 | 8.0 | 21.9 | 10.2 | 5.1 |
| agent_hard | 1.1 | 8.0 | 16.3 | 10.9 | 14.8 |
| blender | 1.1 | 7.7 | 11.4 | 8.6 | 14.6 |
| cve | 0.9 | 7.5 | 18.7 | 9.6 | 13.4 |
| agent_knowledge_work | 0.6 | 7.5 | 18.3 | 10.1 | 10.6 |
| refactor | 0.8 | 7.4 | 23.3 | 9.3 | 6.4 |
| code_cuda | 0.9 | 7.3 | 14.0 | 9.4 | 7.8 |
| code_cpp | 1.2 | 7.2 | 22.9 | 12.1 | 9.8 |
| agent_coding | 0.8 | 7.2 | 10.1 | 10.2 | 11.1 |
| repo | 1.0 | 6.8 | 15.5 | 10.9 | 13.5 |
| shell | 0.9 | 6.8 | 19.6 | 9.2 | 7.5 |
| agent_security | 0.5 | 6.4 | 13.5 | 9.6 | 13.2 |
| repo_from_spec | 0.5 | 5.7 | 23.2 | 12.7 | 7.5 |
| puzzles | 0.4 | 5.5 | 25.1 | 8.4 | 11.3 |
| research_math | 0.6 | 5.3 | 17.2 | 10.8 | 22.9 |
| lean_proof | 0.4 | 5.2 | 12.0 | 10.1 | 23.3 |
| code_javascript | 0.4 | 4.8 | 28.7 | 13.0 | 9.9 |
| code_java | 0.4 | 3.0 | 32.4 | 14.9 | 11.6 |

**Experts that others have named.** Khare (qwen-lab, commit bbb3188d) found these experts of Qwen4-35B-A3B active on one kind of text. Part of the output of their layer on our texts, in percent, and the cuts that contain them.

| Layer, expert | Known for | trivia | lookup | reasoning | toolcall | code | planning | chat | In the cuts |
|---|---|---|---|---|---|---|---|---|---|
| 20, 253 | maths | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `idle-40`, `idle-60`, `agent` |
| 24, 45 | maths | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 0.0 | 0.1 | `idle-60`, `random-10` |
| 37, 225 | maths in LaTeX | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `idle-40`, `idle-60`, `agent` |
| 39, 25 | German | 0.1 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | `idle-40`, `idle-60` |
| 38, 252 | Devanagari | 0.3 | 0.2 | 0.1 | 0.5 | 0.1 | 0.5 | 0.1 | `idle-60` |
| 29, 234 | Python | 0.0 | 0.1 | 0.0 | 0.0 | 4.8 | 0.0 | 0.3 | `skill-10` |
| 21, 148 | tool calls in JSON | 14.9 | 13.2 | 5.3 | 3.2 | 3.9 | 3.5 | 1.7 | `trivia-10`, `random-10` |

**A router in BF16.** Recorded scores of Qwen4-35B-A3B, 11998 tokens in 40 layers. After rounding to BF16 the 8th and the 9th expert are level in 158438 of 479920 choices (33.0%; by layer 25.6 to 43.4%), in binary32 in 2. 11998 tokens have such a tie in at least one layer. The last chosen score lies between -5.444 and -1.539.

All 8 weights keep their bits when the router rows of the cut experts, which are never chosen here, are taken out, in percent of the choices. The scores are in BF16.

| Softmax | common cut | the cuts for single texts |
|---|---|---|
| over all experts, in binary32 | 1.3 (5743 of 442480) | 1.3 (1064 of 82160) |
| over all experts, in binary32, the weights then rounded to BF16 | 100.0 (442444 of 442480) | 100.0 (82157 of 82160) |
| over all experts, in BF16 | 2.5 (10929 of 442480) | 2.5 (2040 of 82160) |
| over the chosen experts only | 100, the other rows do not enter | 100, the other rows do not enter |

**Recorded sessions.** Qwen4-35B-A3B, 16,573 tokens of an agent at work in 10 sessions on 8 tasks. The least used experts are chosen on the other tasks and on 32 chats.

| Experts cut | Tokens until a session needs one (median) | The same for a random cut | Tokens that need a cut expert |
|---|---|---|---|
| 1% | 472 | 0 | 0.2% |
| 2% | 27 | 0 | 3.2% |
| 5% | 5 | 0 | 30.4% |
| 10% | 0 | 0 | 73.8% |
| 20% | 0 | 0 | 98.1% |
| 30% | 0 | 0 | 99.9% |
| 50% | 0 | 0 | 100.0% |

**How long does a cut of all unused experts last?** Texts in random order. Predicted from what was seen so far: tokens watched, divided by the number of experts that exactly one of them has used (Good 1953).

| Texts | Tokens watched | Experts unused so far | Used by one token only | Predicted mean wait, tokens | Observed mean wait | Observed median |
|---|---|---|---|---|---|---|
| agent | 2035 | 668 | 357 | 8 | 8 | 3.5 |
| agent | 6026 | 308 | 152 | 40 | 30 | 11 |
| agent | 10844 | 208 | 81 | 135 | 103 | 69 |
| chats | 2187 | 458 | 225 | 11 | 26 | 18 |
| chats | 5217 | 180 | 86 | 62 | 85 | 48 |
| chats | 10163 | 114 | 55 | 187 | 221 | 160.5 |

**Nothing cut, but not all experts in memory.** Expert loads per token in the same sessions, tokens one by one; every token uses 320 experts.

| Experts that fit into memory | Any rule, at least | Least recently used | Fixed set from other tasks |
|---|---|---|---|
| 25% | 29.6 | 64.7 | 126.3 |
| 50% | 7.7 | 19.9 | 48.3 |
| 60% | 4.2 | 11.7 | 30.4 |
| 80% | 0.8 | 2.4 | 8.0 |
| 90% | 0.2 | 0.5 | 1.9 |

**The cuts of the benchmark on these sessions.**

| Cut | Experts cut | Part of all choices that falls on them | Tokens until a session needs one (median) | Tokens that need a cut expert |
|---|---|---|---|---|
| `trivia-1` | 1.0% | 0.46% | 0 | 65.5% |
| `trivia-3` | 3.0% | 1.53% | 0 | 92.9% |
| `trivia-10` | 10.0% | 6.74% | 0 | 99.9% |
| `skill-10` | 10.0% | 17.98% | 0 | 100.0% |
| `idle-40` | 40.0% | 24.43% | 0 | 100.0% |
| `idle-60` | 60.0% | 45.18% | 0 | 100.0% |
| `random-10` | 10.0% | 10.35% | 0 | 100.0% |
| `agent` | 6.0% | 2.73% | 4 | 95.1% |

**Does a wide safety distance help?** Cut are the experts that stay behind the chosen ones by at least this distance in the router score in all tool calls, plans and look-ups of the benchmark; tried on the recorded sessions. (How such cuts do on new texts of the benchmark is in the table above.)

| Distance | Experts cut | Tokens until a session needs one (median) | Tokens that need a cut expert | Sessions that need none |
|---|---|---|---|---|
| 0.25 | 314 (3.1%) | 9 | 76.2% | 0 of 10 |
| 0.5 | 123 (1.2%) | 29 | 42.0% | 0 of 10 |
| 0.75 | 48 (0.5%) | 168 | 18.6% | 1 of 10 |
| 1 | 13 (0.1%) | 370 | 5.0% | 1 of 10 |
