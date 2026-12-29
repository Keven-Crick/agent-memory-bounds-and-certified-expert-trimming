# Storage Lower Bounds for Tool-Using Agents and Kernel-Checked Exact Expert Trimming in Sparse and Dense Language Models

**Author:** Keven Crick (`kevencrick@icloud.com`, ORCID [0009-0005-1705-5205](https://orcid.org/0009-0005-1705-5205), Independent Researcher)
**Version:** 1.0.0 (December 29, 2026) | **License:** Apache-2.0
**Version DOI:** [10.5281/zenodo.25764983](https://doi.org/10.5281/zenodo.25764983) | **Concept DOI:** [10.5281/zenodo.25764982](https://doi.org/10.5281/zenodo.25764982)
**Repository:** [https://github.com/Keven-Crick/agent-memory-bounds-and-certified-expert-trimming](https://github.com/Keven-Crick/agent-memory-bounds-and-certified-expert-trimming)

This repository archives the camera-ready manuscript (`latex/main.tex`, `latex/references.bib`, `latex/main.pdf`, 33 pages, 68 references in exact 1:1 BibTeX parity, 3 inline vector TikZ figures, zero embedded rasters, zero Type-3 fonts) and the complete Tier-1 offline reproducibility package (`repro/`: 106 manifest-listed files plus `repro/SHA256SUMS`, `13.71 MiB` total, zero pretrained model weights, zero precompiled `.olean` or ELF binaries, and zero `.github/workflows/` CI files). Model-free NumPy and C++20 recorded replay pairs with a single SHA-256-pinned companion release asset (`recorded-replay-v1.0.0.tar`, `87,142,400 B` = `83.11 MiB`, no model weights) hosted on GitHub Releases and Zenodo.

Evaluated public checkpoints (weights not redistributed; SHA-256 hashes pinned in `repro/engine/data/models.json`): `Qwen4-35B-A3B` (`yanauto/Qwen4-35B-A3B-Heretic-NVFP4`), `Muse-Glimmer-1.5-30B` (`L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt`), `OLMoE-1B-7B-0924` (`allenai/OLMoE-1B-7B-0924`), and `Qwen3.5-2B` (`Qwen/Qwen3.5-2B`).

## Contribution Classification, Compounding Leverage, and Search-Boundary Disclosure

- **Contribution Badges:** **Formalization** · **Rediscovery + Extension** · **Independent Verification**. **No claim in this release is labeled Original Discovery.**
- **Key Prior-Art Attributions:** Independently complements **SHED** (Liu et al., [arXiv:2612.43735v1](https://arxiv.org/abs/2612.43735v1)), which decouples parametric recall from agentic execution in sparse MoEs including `Qwen4-35B-A3B` and establishes the section 5.1 *prior-driven faithfulness* confound adopted here as an explicit fence on `40/40` contradictory-source `lookup` accuracy. Formal storage bounds extend Houliston et al. ([arXiv:2508.20755v1](https://arxiv.org/abs/2508.20755v1)) and Allen-Zhu and Li ([arXiv:2404.05405v1](https://arxiv.org/abs/2404.05405v1)); routing and BF16 proofs extend Marosi ([arXiv:2612.04520v1](https://arxiv.org/abs/2612.04520v1)), West ([xmattwest/autohalo](https://github.com/xmattwest/autohalo)), Khare ([Siddhant-K-code/qwen-lab](https://github.com/Siddhant-K-code/qwen-lab)), and contemporary Lean 4.37.0 BF16 non-interference in `pizzy00/averyputer`; external curvature cross-checks use Apache-2.0 `MouseWurX` (`5e9fbfc6`, zero GPL-3.0 `WickTrim` code reused); adjacent distinct prefill-routing and route-gated activation-steering work on frozen 4-bit `Qwen3.5-9B` is credited neutrally to David J. Beveridge ([10.5281/zenodo.24963068](https://doi.org/10.5281/zenodo.24963068), Concept [10.5281/zenodo.24963067](https://doi.org/10.5281/zenodo.24963067), CC-BY-4.0). Six verbatim `CertEdit.*` foundation modules come from our published NVFP4 compilation and weight-editing archive ([10.5281/zenodo.25734298](https://doi.org/10.5281/zenodo.25734298), Concept [10.5281/zenodo.25734297](https://doi.org/10.5281/zenodo.25734297)). See `repro/ATTRIBUTION.md` and the 68-entry `latex/references.bib`.
- **Compounding Leverage:** (1) Architecture-free storage bounds (`Worlds`, `Agent`, `Storage`), including the partial-retention self-knowledge tax (`half_costs_all`) and exact 70-bit NVFP4 block ceiling (`4.344` bits/weight), apply to any model class; (2) order-based routing invariance, BF16 tie/renormalization iff laws, and packed 32-token bit-arithmetic checkers (`Route`, `Network`, `Ties`, `Packed`, `Strip`, `Rounded`) certify any top-`k` router; (3) exact integer dual share floors (`Choice`) bound arbitrary two-workload pruning trade-offs; (4) the 784-line deterministic C++20 engine executes four public architectures bit-identically across `x86_64` and `aarch64` in 1 to 2 GiB RAM.
- **Dated Prior-Art Search Boundary (2026-12-29 UTC):** Public-API sweeps on 2026-12-29 UTC covered arXiv, Zenodo, Crossref, OpenAlex, GitHub, and Hugging Face. Paywalled journals, MathSciNet, zbMATH, theses, and unindexed private repositories were not exhaustively covered, and no global priority claim is made.

## Exact Anti-Inflation Lean 4.37.0 Accounting

Both Lean packages (`repro/lean/trim` for `MsrTrim` and `repro/lean/probe` for `MsrProbe`) pin `leanprover/lean4:v4.37.0` (`8ace68f13a4e75a6379035dc8cb6366221ca8c1d`, `Init` SHA-256 `b169f478e14243e0acc14d96a55f381b4b7627a1ee1d30266666311c75602c5c`) with `packages = []` in `lake-manifest.json` (pure `Init`, zero Mathlib, zero `sorry`, zero custom `axiom`, zero `native_decide`, zero `bv_decide`, zero `unsafe`, zero `partial`, zero `Float`). Every audited theorem uses only subsets of `{propext, Classical.choice, Quot.sound}`.

Subtracting **`109` cross-package duplicates** (`68` `CertEdit.*` + `41` `MsrTrim.*`) from `348` `Audit.lean` appearances (`170` `MsrTrim` + `178` `MsrProbe`) yields **`239` distinct public audited theorems across `28` distinct library modules**: **`68` verbatim imported `CertEdit.*` theorems** (byte-identical to `10.5281/zenodo.25734298`) plus **`171` genuinely new theorems** (`102` `MsrTrim` core theory + `57` `MsrProbe` theory/checker + `12` `MsrProbe` kernel-evaluated model data theorems).

| Component | Distinct Modules | Distinct Public Theorems | Verification Status |
|---|---:|---:|---|
| Imported `CertEdit.*` foundation | 6 | 68 | Verbatim byte-identical import (`10.5281/zenodo.25734298`) |
| New `MsrTrim.*` core theory (`lean/trim`) | 11 | 102 | Dual-ISA `--fresh` + Dual-ISA `nanoda` (`5,461` decls) + `26/26` Dual-ISA mutants |
| New `MsrProbe.*` theory & packed checker (`lean/probe`) | 5 | 57 | Dual-ISA `--fresh Audit` + Dual-ISA `nanoda` (`5,747` decls) + `33/33` Dual-ISA mutants |
| New `MsrProbe.*` kernel-evaluated certs & floors (`lean/probe`) | 6 | 12 | Regenerated `Qwen4Use.lean` (`0/10,240` diffs, `3.4048%` / `9.7794%`) Dual-ISA PASS (`f8d54768a0e3`) |
| **Deduplicated union** | **28** | **239** | **68 verbatim imported + 171 genuinely new (`59/59` Dual-ISA localized mutants refused)** |

## Three-Tier Trust Boundary and Headline Findings

1. **Tier 1 (Pure-`Init` Lean `4.37.0` + independent Rust `nanoda` kernels):**
   - `239` distinct public theorems (`68` imported + `171` new), `59/59` Dual-ISA localized semantic mutants (`26` `MsrTrim` + `33` regenerated `MsrProbe`, `150.8 s` `x86_64` / `158.2 s` `aarch64`, digest `82f6d9b9adbc`; `0/33` touch `Qwen4Use.lean`).
   - `88` kernel-evaluated whole-text bit-exact routing certificates with explicit slack separation: **`74` `Qwen4-35B-A3B` texts** (`60` common `Qwen4Agent` cutting `611/10,240` experts + `14` per-text `Qwen4Own`) at **BF16-safe `46/1024` slack** with `in_range` proved, and **`14` `OLMoE-1B-7B` texts** (`OlmoeOwn`) at **non-BF16 `14/1024` slack** (binary32-only).
   - Kernel-evaluated universal dual core-output floors (Theorem `floor_of_gain`): **`9.78%`** (`9.7794%`, quarter `3.4048%`) for regenerated `Qwen4Use.lean`, **`16.87%`** (`16.8674%`, quarter `5.8261%`) for `OlmoeUse.lean`, and **`39.50%`** (`39.4987%`) for dense `Qwen35Use.lean`.
2. **Tier 2 (Exact-integer Python replay outside Lean):**
   - **`Muse-Glimmer-1.5-30B` (`1,038,336` dense neurons): `39.21%`** (`39.2083%`, quarter `16.5670%`) evaluated strictly by **Tier-2 exact-integer Python replay**, NOT Lean kernel evaluation.
   - Default-mix sparse-vs.-dense floor gap: **`4.01x`** for the 30B pair (`39.21% / 9.78%`) and **`2.34x`** for the smaller control pair (`39.50% / 16.87%`), persisting under matched token-summed mix controls (`3.02x` / `1.94x` with `lookup`; `8.75x` / `3.67x` without `lookup`).
   - Byte-exact `make_lean.py bank` regeneration parity (`0` diffs across `OlmoeUse.lean`, `Qwen4Use.lean`, `Qwen35Use.lean`), `check_cert.py` (`7/7` corruptions caught per module), `router.py` BF16 tie/weight-drift checks, and `(33, 0)` first-pass prefix-bug forensic recount.
3. **Tier 3 (Deterministic 784-line C++20 IEEE-754 engine, `-ffp-contract=off`):**
   - `1%` ratio-ranked unit removal (`trivia-1`) erases about half of known PopQA trivia in both 30B checkpoints (`51/100` kept in `Qwen4`, `27/58` in `Glimmer`), led by entertainment credits (`4/40`, `0/20`) while capitals persist (`31/33`, `22/24`) even above `90%` confidence, with lower agent shift in MoE than dense (`2.6%` vs. `4.6%` at `1%`; `9.0%` vs. `13.0%` at `10%`) and immediate ordinary-prose shift (`16.6%` / `9.8%`).
   - `40/40` contradictory-source `lookup` retention is fenced per SHED section 5.1 as context-override obedience, not conflict-free open-book reading retention.
   - Real-session longevity negative law (`16,573` tokens across 10 real `Qwen4` agent sessions): `95.15%` of tokens collide with the `611`-expert common cut (`42.00%` even at router-score margin `d = 0.50`, where `0/170` benchmark held-outs break), matching Good-Turing forecasts (`135.3` predicted vs. `103.0` observed tokens) and showing that exact dynamic caching at `50%` residency (`7.72` Belady, `19.92` LRU vs. `48.31` fixed loads/token; `1 expert = 1,728 KiB = 1.6875 MiB`) dominates static exact pruning.
   - Dual-ISA bit-identity verified on the engine self-test (`b08fc27c8d5f7baa`), `5` matched full model-run twins (`arms-olmoe-trivia`, `certify-olmoe`, `certify-qwen4-r10`, `refs-glimmer`, `refs-qwen4`), and all `18` replay receipts (`9` Dual-ISA pairs in `repro/replays/`); remaining `128/138` model runs ran on one ISA each using the same deterministic engine.

## Companion Release Asset

Model-free NumPy + C++20 replay uses one pinned companion archive hosted on GitHub Releases and Zenodo (zero model weights; `84` recorded `.npz` and audit files verified by internal `RECORDED.SHA256SUMS` and `repro/assets.sha256`):

- **Filename:** `recorded-replay-v1.0.0.tar`
- **Size:** `87,142,400` bytes (`85,100.00 KiB` = `83.11 MiB`)
- **SHA-256:** `a2fe8b344bfe6c4e9511f6d894a757e7caa466e73dcde38234fcdadba4ac9bf8`

Download `recorded-replay-v1.0.0.tar` from the `v1.0.0` GitHub Release or Zenodo deposit `10.5281/zenodo.25764983` into a local directory (e.g. `release-assets/`) and pass `--assets release-assets` to `repro/verify.py`.

## Quick Verification Commands

All verifiers are strictly read-only safe (the tree may be `0555`/`0444` and invoked from `/`) and follow a strict fail-closed exit-code contract: `0` = PASS, `1` = check failed, `2` = missing file/tool/companion asset, damaged copy with missing required path, or invalid CLI arguments.

```bash
# 1. Verify root and repro SHA-256 manifests
LC_ALL=C sha256sum -c --strict SHA256SUMS
(cd repro && LC_ALL=C sha256sum -c --strict SHA256SUMS)

# 2. Fast (<10 s) stdlib integrity, Lean hygiene, 239=68+171 parity, 9 Dual-ISA pairs, 31/31 damaged-copy controls
python3 -I -B repro/verify_all.py

# 3. Full model-free NumPy + C++20 replay + byte-exact Use.lean parity using companion asset
python3 -I -B repro/verify.py --assets /path/to/release-assets

# 4. Live Lean 4.37.0 builds, --fresh Audit, planted-false/corrupted-.olean controls, and all 59 semantic mutants
python3 -I -B repro/verify.py --with-lean --pkg all --toolchain /path/to/lean-4.37.0
```

## License

Licensed under the Apache License, Version 2.0 (`LICENSE`). See `repro/ATTRIBUTION.md` for upstream dataset licenses and `NOTICE` disclosures. No `.github/workflows/` CI files are included.
