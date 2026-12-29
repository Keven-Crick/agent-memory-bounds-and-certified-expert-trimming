# Storage Lower Bounds for Tool-Using Agents and Kernel-Checked Exact Expert Trimming in Sparse and Dense Language Models

Version `1.0.0` (Apache-2.0, Copyright 2026 Keven Crick; Version DOI [10.5281/zenodo.25764983](https://doi.org/10.5281/zenodo.25764983), Concept DOI [10.5281/zenodo.25764982](https://doi.org/10.5281/zenodo.25764982)).

Reproducibility repository for **agent-memory-bounds-and-certified-expert-trimming**. Contains two zero-dependency pure-`Init` Lean `4.37.0` proof packages (`lean/trim` and `lean/probe`), a zero-dependency deterministic C++20 inference and pruning engine (`engine/src/`), benchmark tokenization and replay tools (`engine/`), verified result tables and JSON artifacts (`results/`), sanitized cross-architecture replay receipts (`replays/`), and read-only offline verifiers (`verify_all.py` and `verify.py`).

## Contribution Classification and Compounding Leverage

Following a four-category contribution classification (*Original Discovery*, *Formalization*, *Independent Verification*, *Rediscovery + Extension*), no claim in this repository is labeled *Original Discovery* (public literature sweeps are non-exhaustive; see the manuscript for dated coverage disclosures):

| Result Cluster | Contribution Badge(s) | Scope and Key Prior Art |
|---|---|---|
| Agent storage lower bounds (`MsrTrim.{Worlds,Agent,Storage}`, 44 new Lean theorems) | **Formalization**, **Rediscovery + Extension** | Formalizes architecture-free in-weight vs. in-tool bounds (Houliston et al., [arXiv:2508.20755](https://arxiv.org/abs/2508.20755); Allen-Zhu and Li, [arXiv:2404.05405](https://arxiv.org/abs/2404.05405); Basareh et al., [arXiv:2610.34553](https://arxiv.org/abs/2610.34553)), mixed weight-transcript conservation, error balls, partial-retention self-knowledge index cost (`half_costs_all`), and exact NVFP4 70-bit block capacity. |
| Exact expert/neuron cutting, mass bounds, entanglement floor (`MsrTrim.{Route,Network,Margin,Mass,Dense,Entangle,Cert,Sharp}`, 58 new Lean theorems) | **Formalization**, **Rediscovery + Extension** | Formalizes depth-independent causal prefix invariance from routing order alone, attained `mB` / `2mB` drop and reroute bounds, signed last-layer dense top-1 certificates, linear-span entanglement floor (cf. Wybitul et al., [arXiv:2609.02285](https://arxiv.org/abs/2609.02285); Xu, [arXiv:2612.21007](https://arxiv.org/abs/2612.21007); Wang et al., [arXiv:2611.17864](https://arxiv.org/abs/2611.17864)), and sharpness witnesses. |
| Router tie/renumbering/BF16-renormalization theory (`MsrProbe.{Choice,Packed,Strip,Rounded,Ties}`, 57 new Lean theorems) and kernel-checked certificates/floors (`OlmoeOwn`, `Qwen4Own`, `Qwen4Agent`, `OlmoeUse`, `Qwen4Use`, `Qwen35Use`, 12 new theorems) | **Formalization**, **Rediscovery + Extension** | Formalizes exact iff conditions for top-`k` routing ties and softmax-over-all router-row non-invariance (Marosi, [arXiv:2612.04520](https://arxiv.org/abs/2612.04520); West, [xmattwest/autohalo](https://github.com/xmattwest/autohalo); Khare, [Siddhant-K-code/qwen-lab](https://github.com/Siddhant-K-code/qwen-lab); contemporary Lean 4.37.0 BF16 non-interference in `pizzy00/averyputer`), packed certificates for 88 whole texts (74 Qwen4 texts [60 common + 14 per-text] at BF16-safe `46/1024` slack with `in_range` proved; 14 OLMoE texts at non-BF16 `14/1024` slack), and universal dual share floors (`byRatio_best`, `floor_of_gain`). |
| Matched MoE-vs.-dense trivia-vs.-agent trimming (`Qwen4-35B-A3B` vs. `Muse-Glimmer-1.5-30B`; `OLMoE-1B-7B` vs. `Qwen3.5-2B`) | **Rediscovery + Extension**, **Independent Verification** | Independently complements **SHED** (Liu et al., [arXiv:2612.43735](https://arxiv.org/abs/2612.43735)), which decouples parametric recall from agentic execution in sparse MoEs including `Qwen4-35B-A3B`, alongside Jin et al. ([arXiv:2310.04680](https://arxiv.org/abs/2310.04680)), Martra ([arXiv:2512.22671](https://arxiv.org/abs/2512.22671)), Li et al. ([arXiv:2505.24593](https://arxiv.org/abs/2505.24593)), He et al. ([arXiv:2606.05538](https://arxiv.org/abs/2606.05538)), Zhang et al. ([arXiv:2609.17515](https://arxiv.org/abs/2609.17515)), and MouseWurX ([5e9fbfc6](https://huggingface.co/datasets/MouseWurX/Qwen4-35B-A3B-Expert-and-Quantization-Statistics)). Adjacent prefill routing and route-gated steering on frozen 4-bit Qwen3.5 appears in Beveridge ([10.5281/zenodo.24963068](https://doi.org/10.5281/zenodo.24963068), Concept [10.5281/zenodo.24963067](https://doi.org/10.5281/zenodo.24963067)). |
| Exact-cut longevity negative law on 16,573-token real Qwen4 agent sessions and Good-Turing / Belady caching bounds | **Rediscovery + Extension**, **Independent Verification** | Extends per-prompt expert concentration (KEEP, [arXiv:2611.36547](https://arxiv.org/abs/2611.36547); DEP, [arXiv:2610.02951](https://arxiv.org/abs/2610.02951)) and dynamic expert caching (Bacon et al., [arXiv:2611.15842](https://arxiv.org/abs/2611.15842); Angelopoulos et al., [arXiv:2509.02408](https://arxiv.org/abs/2509.02408); Good 1953; Belady 1966) with real multi-turn agent-session survival times. |

**Compounding leverage:** (1) `Worlds`, `Agent`, and `Storage` apply to any model class and weight encoding; (2) `Route`, `Network`, `Ties`, `Packed`, `Strip`, and `Rounded` certify any top-`k` router or sparse dispatch table under exact and BF16-rounded scores; (3) `Choice` bounds any two-workload unit-pruning trade-off via exact integer dual certificates; (4) the 784-line C++20 engine executes four public architectures bit-identically across `x86_64` and `aarch64` in 1 to 2 GiB RAM.

## Exact Anti-Inflation Lean 4.37.0 Theorem Accounting

Both Lean packages pin `leanprover/lean4:v4.37.0` with `packages = []` in `lake-manifest.json` (pure `Init`, zero Mathlib, zero `sorry`, zero custom `axiom`, zero `native_decide`, zero `unsafe`, zero `partial`, zero `Float`). Every audited theorem uses only subsets of `{propext, Classical.choice, Quot.sound}`.

Of `348` declaration appearances across `lean/trim/Audit.lean` (`170`) and `lean/probe/Audit.lean` (`178`), **`109` are cross-package duplicates** (`68` `CertEdit.*` + `41` `MsrTrim.*`), leaving **`239` distinct public audited theorems**: `68` verbatim imported `CertEdit.*` theorems from the published companion release (`10.5281/zenodo.25734298` / Concept `25734297`) plus **`171` genuinely new theorems** (`159` general theory/checker + `12` kernel-evaluated model data theorems). The exact SHA-256-deduplicated breakdown across both packages is:

| Component | Distinct Library Modules | Distinct Public Audited Theorems | Provenance |
|---|---:|---:|---|
| Imported `CertEdit.*` (`Edit`, `Field`, `Greedy`, `Norm`, `Sum`, `Top1`) | 6 | 68 | Verbatim byte-identical import from published companion release (`10.5281/zenodo.25734298` / Concept `25734297`) |
| New `MsrTrim.*` core theory (`lean/trim/MsrTrim/*.lean`) | 11 | 102 | New in this release (`4` modules / `41` theorems also imported verbatim in `lean/probe/MsrTrim/`) |
| New `MsrProbe.*` theory and packed checker (`Choice`, `Packed`, `Strip`, `Rounded`, `Ties`) | 5 | 57 | New in this release |
| New `MsrProbe.*` kernel-evaluated model certificates and share floors (`OlmoeOwn`, `Qwen4Own`, `Qwen4Agent`, `OlmoeUse`, `Qwen4Use`, `Qwen35Use`) | 6 | 12 | New in this release (`Qwen4Use.lean` regenerated from final post-prefix-fix `recorded/base_qwen4.npz` with `0/10,240` diffs) |
| **Deduplicated union** | **28** | **239** | **68 verbatim imported + 171 genuinely new (`159` theory/checker + `12` data evaluations)** |

## Headline Measurements and Explicit Scope Fences

* **One unit in a hundred removes about half of known trivia in both 30B-class models:** `trivia-1` retains `51/100` known facts in `Qwen4-35B-A3B` (`4/40` film/music credits, `31/33` capitals) and `27/58` in dense `Muse-Glimmer-1.5-30B` (`0/20` credits, `22/24` capitals), persisting on high-confidence facts (`> 90%` first-token probability: `3/27` credits vs. `30/30` capitals in Qwen4; `0/10` vs. `19/19` in Glimmer).
* **Contradictory-source reading fence (SHED section 5.1):** Both models answer `40/40` contradictory-source `lookup` prompts right under `trivia-1` and `trivia-10` and retain `9/9` (Qwen4) and `10/10` (Glimmer) short tool calls. Following Liu et al. ([arXiv:2612.43735](https://arxiv.org/abs/2612.43735), section 5.1, *Prior-driven faithfulness*), weakening parametric recall removes prior interference under context-memory conflict and can raise counterfactual accuracy even if conflict-free open-book reading degrades; `40/40` therefore certifies contradictory-source obedience, not conflict-free reading retention.
* **Dense vs. MoE collateral cost and universal dual floors:** In agent work, `trivia-1` changes `2.6%` of first choices in Qwen4 (`9.0%` at `trivia-10`, vs. `7.7%` random-10) and `4.6%` in Glimmer (`13.0%` at `trivia-10`, vs. `9.1%` random-10); ordinary prose changes `17%` (Qwen4) and `10%` (Glimmer) at `trivia-1`. Any unit subset capturing at least half of trivia layer output must capture at least **`9.78%`** of core output in Qwen4 (`4,200,206,417 / 42,949,667,983`, `9.7794%`; quarter floor `3.40%`, `1,462,332,502 / 42,949,667,983`, `3.4048%`), **`16.87%`** in OLMoE, **`39.50%`** in Qwen3.5-2B (all three Lean kernel-evaluated), and **`39.21%`** in Muse-Glimmer-1.5-30B (exact-integer Python replay over `1,038,336` neurons, not Lean kernel-evaluated). Under a matched token-summed mix, the half-trivia floor is `13.0%` (Qwen4) vs. `39.2%` (Glimmer) with look-ups and `4.3%` vs. `37.5%` without look-ups.
* **Exact cuts and real-session negative law:** Removing `611/10,240` experts (`6.0%`) preserves every output bit on `60/60` narrow-agent benchmark texts (plus `14` Qwen4 and `14` OLMoE single-text cuts), all Lean-checked with BF16-safe `46/1024` slack on Qwen4 (`14/1024` on OLMoE). On `16,573` tokens of 10 real multi-turn Qwen4 agent sessions, however, `95.1%` of tokens touch an expert removed by the `611`-expert common cut (`42.0%` even at `0.5` router-score margin). Good-Turing forecasting predicts `135` tokens until unseen-expert collision after `10,844` tokens (`103` observed). At 50% expert residency without pruning, Belady's offline optimum requires `7.7` loads/token, LRU `19.9`, and a fixed cross-task set `48.3`.
* **Verification and experimental scope fences:**
  * All `18` archived replay JSON files (`9` Dual-ISA pairs covering `lean/trim` check/mutants/fresh, post-regeneration `lean/probe` `check_fresh` [`--fresh Audit`, Dual-ISA `nanoda` `5,747` decls, digest `f8d54768a0e3`] and `33/33` mutants [`82f6d9b9adbc`, `0/33` touching `Qwen4Use.lean`], C++20+NumPy `replay`, and the `3` historical pre-regeneration `lean/probe` pairs), `5` matched full model-run twins (`arms-olmoe-trivia`, `certify-olmoe`, `certify-qwen4-r10`, `refs-glimmer`, `refs-qwen4`), and the engine arithmetic self-test (`b08fc27c8d5f7baa`) are Dual-ISA verified with bit-identical digests. The remaining `128/138` model runs (`106` `x86_64`, `22` `aarch64`) ran on one architecture each using the same deterministic IEEE-754 engine.
  * Live Dual-ISA certification checked all `88` texts (`14` OLMoE + `14` Qwen4Own + `60` Qwen4Agent, `0` faults, `7/7` corruptions caught) and all `479,920` Qwen4 router choices (`33.01%` BF16 rank-8/9 ties vs. `2` in binary32). Model-free offline replay (`verify.py --assets`) checks the `5`-text (`16,120` layer-position) score-tensor archive and the `2`-text (`8,360`-choice) BF16 router slice in `recorded/scores_*.npz`, reproduces the `(33, 0)` first-pass prefix-bug recount from the `10` sanitized first-pass batch-argument records (`recorded/qwen4_base_run_args.json`), and verifies byte-for-byte regeneration parity of `OlmoeUse.lean`, `Qwen4Use.lean`, and `Qwen35Use.lean`.
  * `Qwen4-35B-A3B` and `Muse-Glimmer-1.5-30B` were evaluated on community NVFP4 ("Heretic") checkpoints; `Qwen3.5-2B` had a small tool-call baseline (`1/8` right in the judged split); `OLMoE` attention layers had answer-accuracy verification rather than external-framework logit cross-checks.
  * See `lean_verification_receipt.json` (`status: "complete"`, `missing: []`) for the full Dual-ISA verification ledger of both `MsrTrim` and regenerated `MsrProbe`.

## Repository Layout

* `lean/trim/` — Pure-`Init` Lean `4.37.0` package `MsrTrim` (`17` library modules, `170` audited theorems: `68` `CertEdit.*` + `102` `MsrTrim.*`).
* `lean/probe/` — Pure-`Init` Lean `4.37.0` package `MsrProbe` (`21` library modules, `178` audited theorems: `68` `CertEdit.*` + `41` `MsrTrim.*` + `57` `MsrProbe` theory/checker + `12` kernel-evaluated model certificates/floors).
* `engine/` — Deterministic C++20 engine (`src/trim.cpp`, `src/model.hpp`, `src/det.hpp`), benchmark texts (`data/suite.json.xz`), model tokenizations (`data/tok_*.json.xz`), pinned model hashes (`data/models.json`), and Python analysis/certificate tools (`probe.py`, `tools/*.py`).
* `results/` — Verified `RESULTS.json`, `sessions.json`, `tables.md`, and reference SVG figures (`pareto.svg`, `use.svg`, `exact.svg`).
* `replays/` — Sanitized settled Dual-ISA replay receipts (`18` JSON files = `9` pairs across `x86_64` and `aarch64`, including post-regeneration `probe_v100_check_fresh_*` and `probe_v100_mutants_*`).
* `verify_all.py` — Fast (`< 10 s`), 631-line pure-stdlib read-only integrity, anti-inflation Lean hygiene, receipt, and damaged-copy refusal verifier (`31/31` in-memory negative controls).
* `verify.py` — Full 598-line read-only verifier adding companion-asset NumPy/C++20 replay (`--assets DIR`) and live Lean `4.37.0` builds, `leanchecker -v --fresh Audit`, planted-false/corrupted-`.olean` checks, and all `59` semantic source mutants (`--with-lean`).
* `assets.sha256` — Pinned SHA-256 of the single companion release asset `recorded-replay-v1.0.0.tar` (`87,142,400 B` = `83.11 MiB`, recorded `.npz` arrays without model weights).

## Verification Commands

All commands are strictly read-only safe (the repository may be `0555`/`0444` and invoked from `/`) and leave no `__pycache__` or temporary directories behind. Exit codes follow a strict fail-closed contract: `0` = PASS, `1` = check failed (checksum mismatch, mutant accepted, digest drift, or Lean/replay error), `2` = missing file/tool/companion asset, damaged copy with missing required path, or invalid CLI arguments.

```bash
# 1. Fast pure-stdlib verification (checksums, source edits, Lean hygiene, 239=68+171 parity, 31/31 damaged-copy controls)
python3 -I -B verify_all.py

# 2. Full model-free NumPy + C++20 replay + byte-exact OlmoeUse/Qwen4Use/Qwen35Use parity using companion release asset
python3 -I -B verify.py --assets /path/to/release-assets

# 3. Live Lean 4.37.0 verification (build, #print axioms, leanchecker -v --fresh Audit, planted-false, corrupted .olean, all mutants)
python3 -I -B verify.py --with-lean --pkg trim --toolchain /path/to/lean-4.37.0
python3 -I -B verify.py --with-lean --pkg probe --toolchain /path/to/lean-4.37.0

# 4. Complete end-to-end replay (companion asset + both Lean 4.37.0 packages)
python3 -I -B verify.py --assets /path/to/release-assets --with-lean --pkg all --toolchain /path/to/lean-4.37.0
```

## Licence

Apache License, Version 2.0 (`LICENSE`). See `ATTRIBUTION.md` for upstream dataset licenses and `NOTICE` disclosures. No GitHub Actions workflows are included.
