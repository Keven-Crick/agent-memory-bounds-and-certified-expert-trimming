# Attribution

Code, Lean 4 formalizations, certificates, recorded measurements, and documentation in this package: copyright 2026 Keven Crick, licensed under the Apache License, Version 2.0 (see `LICENSE`).

## Inherited Lean Library Modules

Six modules in `lean/trim/CertEdit/` and `lean/probe/CertEdit/` (`Edit.lean`, `Field.lean`, `Greedy.lean`, `Norm.lean`, `Sum.lean`, `Top1.lean`, totaling 68 public audited theorems) are copied verbatim (SHA-256 byte-identical) from the published companion release *Certified NVFP4 Program Compilation and Exact Weight Editing for Frozen Transformers* (Keven Crick, 2026, Version DOI `10.5281/zenodo.25734298`, Concept DOI `10.5281/zenodo.25734297`, Apache License 2.0). Four modules in `lean/probe/MsrTrim/` (`Cert.lean`, `Network.lean`, `Route.lean`, `Worlds.lean`, 41 public theorems) are verbatim copies of the same files in `lean/trim/MsrTrim/`. All theorem counts in this repository deduplicate these verbatim copies (`239` distinct public audited theorems = `68` verbatim imported `CertEdit.*` + `171` new theorems).

## Models

No model weights are redistributed in this repository or its companion release asset. SHA-256 hashes of all evaluated weight files and tensor indices are pinned in `engine/data/models.json`.

| Model | Evaluated Checkpoint & Pinned Revision | Base Model Reference | Licence |
|---|---|---|---|
| OLMoE-1B-7B-0924 | [allenai/OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924) (`6d84c48581ece794365f2b8e9cfb043c68ade9c5`) | Muennighoff et al. ([arXiv:2409.02060](https://arxiv.org/abs/2409.02060)) | Apache 2.0 |
| Qwen3.5-2B | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (`15852e8c16360a2fea060d615a32b45270f8a8fc`) | Qwen Team | Apache 2.0 |
| Qwen4-35B-A3B (NVFP4) | [yanauto/Qwen4-35B-A3B-Heretic-NVFP4](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4) (`839340506dfd6c3dbfe0c9fdee2cc3704e011528`) | Official base [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c93e56b88723`); deployment analysis Yadav et al. ([arXiv:2612.17856](https://arxiv.org/abs/2612.17856)) | Apache 2.0 |
| Muse-Glimmer-1.5-30B (NVFP4) | [L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt](https://huggingface.co/L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt) (`7a76cb63845bf6b93fea1a45476dec3cf44d18c1`) | Abtahizadeh et al., *Muse Glimmer 30B: An On-Device Agentic Model* ([arXiv:2610.24628](https://arxiv.org/abs/2610.24628)) | Apache 2.0 |

The last two evaluated checkpoints are 4-bit NVFP4 community variants ("Heretic") of Qwen4-35B-A3B and Muse-Glimmer-1.5-30B.

## Benchmark Texts

`engine/data/suite.json.xz` (lossless XZ compression of the exact benchmark JSON pinned by SHA-256 `b59f5cf8c31f3265eb88ae1cd5f296a6b1dbc010c201a05d77c3cf2ae1ba2762`) contains 2,047 short texts drawn from the following public sources (some shortened):

| Kind | Source | Licence & Copyright Notice |
|---|---|---|
| `trivia`, `lookup` | [PopQA](https://github.com/AlexTMallen/adaptive-retrieval) by Mallen, Asai, Zhong, Das, Khashabi, and Hajishirzi ([arXiv:2212.10511](https://arxiv.org/abs/2212.10511)). Contradictory search-result passages in `lookup` were authored for this study by pairing another entity's answer of the same relation type | MIT, copyright 2023 Alex Mallen |
| `reasoning` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) by Cobbe et al. ([arXiv:2110.14168](https://arxiv.org/abs/2110.14168)) | MIT, copyright OpenAI |
| `code` | [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) by Chen et al. ([arXiv:2107.03374](https://arxiv.org/abs/2107.03374)) | MIT, copyright OpenAI |
| `chat` | [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) by the OpenAssistant contributors ([arXiv:2304.07327](https://arxiv.org/abs/2304.07327)) | Apache 2.0 |
| `commonsense` | [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) by Talmor, Herzig, Lourie, and Berant ([arXiv:1811.00937](https://arxiv.org/abs/1811.00937)) | MIT |
| `toolcall`, `planning`, `common` | Authored for this study | Apache 2.0, copyright 2026 Keven Crick |
| `prose` | 15 pages of United States federal government agencies, works in the public domain under 17 U.S.C. section 105 (listed below) | Public Domain (US Government) |

US federal agency pages in `prose`:

* [National Archives, The Declaration of Independence: A History](https://www.archives.gov/founding-docs/declaration-history)
* [NIST, A Brief History of Atomic Time](https://www.nist.gov/atomic-clocks/brief-history-atomic-time)
* [National Park Service, Birth of a National Park](https://www.nps.gov/yell/learn/historyculture/yellowstoneestablishment.htm)
* [National Weather Service, Lightning Science: Overview](https://www.weather.gov/safety/lightning-science-overview)
* [National Park Service, The First Flight](https://www.nps.gov/wrbr/learn/historyculture/thefirstflight.htm)
* [NASA, Webb Mission Overview](https://science.nasa.gov/mission/webb/about-overview/)
* [National Park Service, What Was the Klondike Gold Rush?](https://www.nps.gov/klgo/learn/goldrush.htm)
* [National Archives, The Constitution: How Did it Happen?](https://www.archives.gov/founding-docs/constitution/how-did-it-happen)
* [EPA, Basic Ozone Layer Science](https://www.epa.gov/ozone-layer-protection/basic-ozone-layer-science)
* [National Park Service, Death Valley Geology](https://www.nps.gov/deva/learn/nature/geology.htm)
* [NIST, Kilogram: Introduction](https://www.nist.gov/si-redefinition/kilogram-introduction)
* [National Park Service, Creating the Statue of Liberty](https://www.nps.gov/stli/learn/historyculture/places_creating_statue.htm)
* [NOAA, What is an estuary?](https://oceanservice.noaa.gov/facts/estuary.html)
* [National Park Service, Rocky Mountain Glaciers](https://www.nps.gov/romo/learn/nature/glaciers.htm)
* [NOAA, What is sonar?](https://oceanservice.noaa.gov/facts/sonar.html)

## Recorded Sessions and External Expert Statistics

* `recorded/routes_qwen4.npz` (inside the companion asset `recorded-replay-v1.0.0.tar`) stores only integer expert indices chosen by Qwen4-35B-A3B across 10 multi-turn agent sessions (16,573 tokens) and 32 chat replies. No prompt text, user content, or personally identifiable information is included.
* `recorded/other_qwen4.npz` (inside `recorded-replay-v1.0.0.tar`) is an extract generated via `engine/tools/other_data.py` from [MouseWurX/Qwen4-35B-A3B-Expert-and-Quantization-Statistics](https://huggingface.co/datasets/MouseWurX/Qwen4-35B-A3B-Expert-and-Quantization-Statistics), commit `5e9fbfc6da29fa496932a4aff24df9fad2d4248b`, licensed under Apache License 2.0. Modification: only estimated per-expert removal cost summed over the three MLP matrices per domain (31 domains) and token activation counts are retained. Clean-room licensing note: no code from MouseWurX's separate GPL-3.0 repository `WickTrim` was reused. The upstream `NOTICE` file is preserved verbatim below:

```text
Qwen4-35B-A3B-Expert-and-Quantization-Statistics

Measurements made by MouseWurX, December 2026, by running:
  https://huggingface.co/Qwen/Qwen4-35B-A3B
  https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored
The model card gives the licence as the Apache License, version 2.0. A copy is in LICENSE.
The files here hold measurements, not model weights.
This is not an official release, and the model's makers do not endorse it.
```

## Prior Work and Methods

Unit-share ranking by router weight times output norm follows REAP (Lasby et al., [arXiv:2510.13999](https://arxiv.org/abs/2510.13999)). See the accompanying manuscript Related Work (68-entry bibliography in `../latex/references.bib`) and `README.md` for full prior-art attributions, including SHED (Liu et al., [arXiv:2612.43735](https://arxiv.org/abs/2612.43735)), Houliston et al. ([arXiv:2508.20755](https://arxiv.org/abs/2508.20755)), Marosi ([arXiv:2612.04520](https://arxiv.org/abs/2612.04520)), West ([xmattwest/autohalo](https://github.com/xmattwest/autohalo)), Khare ([Siddhant-K-code/qwen-lab](https://github.com/Siddhant-K-code/qwen-lab)), Beveridge ([10.5281/zenodo.24963068](https://doi.org/10.5281/zenodo.24963068), Concept [10.5281/zenodo.24963067](https://doi.org/10.5281/zenodo.24963067), CC-BY-4.0), and `pizzy00/averyputer`.
