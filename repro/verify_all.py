#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Fast (< 60 s) pure-stdlib read-only integrity, Lean hygiene, receipt, and negative-control verifier.

Usage:
    python3 -I -B verify_all.py [--out FILE]

Read-only safe: nothing is written inside this repository directory (can be 0555/0444 and invoked from /).
Requires Python 3.11+ standard library only (no NumPy, no C++ compiler, no Lean toolchain).
Exit codes: 0 = PASS, 1 = check failed, 2 = damaged copy or usage error.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import lzma
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent

AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN_RE = re.compile(
    r"\b(sorry|admit|axiom|native_decide|bv_decide|unsafe|partial|implemented_by|extern|ofReduceBool|Float|sqrt)\b"
)
CERTEDIT_PINNED = {
    "Edit": "3fd7016dd189d35a8104afd45a8413f13be58279cc11629e2e3961e7cbf2cbfb",
    "Field": "d6ebcbe2942d1a3cd412670734a70b0fe02f730bd68724d7497d8edb18172cad",
    "Greedy": "b747c9eb96062793d25d27003666e84fa359b58294593f6a77a41fbda1073d1f",
    "Norm": "593298ce61bb9f46328b295a588b3b5930ff78dcb6e5359e43dcdf0804ea787a",
    "Sum": "87c305ad7cd26d010a60b27714930e335da77757b0a4a6155b0563ed0d2735a2",
    "Top1": "da298f58aaa43818ad75edefe1090046aba2bd56f660c99af797869443497e16",
}
SHARED_MSRTRIM = ("Cert", "Network", "Route", "Worlds")
EXPECTED_COUNTS = {
    "trim_modules": 17,
    "trim_theorems": 170,
    "probe_modules": 21,
    "probe_theorems": 178,
    "distinct_modules": 28,
    "distinct_theorems": 239,
    "imported_certedit_theorems": 68,
    "new_msrtrim_theorems": 102,
    "new_msrprobe_theory_theorems": 57,
    "new_msrprobe_data_theorems": 12,
    "new_total_theorems": 171,
    "trim_mutants": 26,
    "probe_mutants": 33,
}
DATA_MODS = {"OlmoeOwn", "Qwen4Own", "Qwen4Agent", "OlmoeUse", "Qwen4Use", "Qwen35Use"}
THEORY_MODS = {"Choice", "Packed", "Strip", "Rounded", "Ties"}


class Failed(Exception):
    pass


class Missing(Exception):
    pass


def need(ok: bool, msg: str, exc: type[Exception] = Failed) -> None:
    if not ok:
        raise exc(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FileView:
    """Read-only filesystem view with optional in-memory overlay (for zero-write negative controls)."""

    def __init__(self, root: Path, overrides: dict[str, bytes | None] | None = None):
        self.root = root
        self.overrides: dict[str, bytes | None] = overrides or {}

    def exists(self, rel: str) -> bool:
        if rel in self.overrides:
            return self.overrides[rel] is not None
        return (self.root / rel).is_file()

    def read_bytes(self, rel: str) -> bytes:
        if rel in self.overrides:
            val = self.overrides[rel]
            if val is None:
                raise Missing(f"missing file: {rel}")
            return val
        p = self.root / rel
        if not p.is_file():
            raise Missing(f"missing file: {rel}")
        return p.read_bytes()

    def read_text(self, rel: str) -> str:
        return self.read_bytes(rel).decode("utf-8")

    def read_json(self, rel: str) -> dict:
        try:
            data = json.loads(self.read_text(rel))
        except Exception as exc:
            raise Failed(f"malformed JSON {rel}: {exc}") from exc
        need(isinstance(data, dict), f"non-object JSON in {rel}")
        return data

    def sha256(self, rel: str) -> str:
        return sha256_bytes(self.read_bytes(rel))

    def list_files(self, prefix: str = "") -> list[str]:
        found = {
            p.relative_to(self.root).as_posix()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        for k, v in self.overrides.items():
            if v is None:
                found.discard(k)
            else:
                found.add(k)
        if prefix:
            pf = prefix.rstrip("/") + "/"
            return sorted(f for f in found if f.startswith(pf))
        return sorted(found)


def check_sha256sums(v: FileView) -> dict[str, str]:
    raw = v.read_text("SHA256SUMS")
    listed: dict[str, str] = {}
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        need(len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]) is not None, f"malformed SHA256SUMS line: {s[:80]}")
        digest, rel = parts[0], re.sub(r"^\./", "", parts[1])
        need(rel not in listed, f"duplicate entry in SHA256SUMS: {rel}")
        listed[rel] = digest
    actual_files = [f for f in v.list_files() if f != "SHA256SUMS"]
    actual_set = set(actual_files)
    listed_set = set(listed.keys())
    need(not (listed_set - actual_set), f"missing files listed in SHA256SUMS: {sorted(listed_set - actual_set)[:5]}", Missing)
    need(not (actual_set - listed_set), f"unhashed stray files outside SHA256SUMS: {sorted(actual_set - listed_set)[:5]}")
    for rel, digest in listed.items():
        got = v.sha256(rel)
        need(got == digest, f"SHA256SUMS mismatch for {rel}: got {got[:16]} want {digest[:16]}")
    return listed


def check_assets_manifest(v: FileView) -> dict[str, str]:
    exp = v.read_json("expected_output.json")
    raw = v.read_text("assets.sha256")
    assets: dict[str, str] = {}
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        need(len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]) is not None, f"malformed assets.sha256 line: {s[:80]}")
        assets[parts[1].strip()] = parts[0]
    ca = exp["companion_asset"]
    need(assets == {ca["filename"]: ca["sha256"]}, f"assets.sha256 mismatch vs expected_output.json: {assets}")
    return assets


def check_source_edits(v: FileView) -> dict[str, int]:
    se = v.read_json("source_edits.json")
    unch = se.get("unchanged", {})
    edit = se.get("edited", {})
    regen = se.get("regenerated", {})
    newf = se.get("new", {})
    all_keys = set(unch) | set(edit) | set(regen) | set(newf)
    need(len(all_keys) == len(unch) + len(edit) + len(regen) + len(newf), "overlapping keys in source_edits.json")
    actual = set(f for f in v.list_files() if f not in {"SHA256SUMS", "source_edits.json"})
    need(all_keys == actual, f"source_edits.json coverage mismatch: missing={sorted(actual - all_keys)[:5]} extra={sorted(all_keys - actual)[:5]}")

    for rel, rec in unch.items():
        need(v.sha256(rel) == rec["sha256"], f"source_edits unchanged hash mismatch: {rel}")

    for rel, rec in edit.items():
        raw = v.read_bytes(rel)
        need(sha256_bytes(raw) == rec["sha256_published"], f"source_edits published hash mismatch: {rel}")
        kind = rec["kind"]
        if kind == "xz_compress":
            dec = lzma.decompress(raw)
            need(sha256_bytes(dec) == rec["sha256_recorded"], f"source_edits xz reverse hash mismatch: {rel}")
        elif kind == "line_replacements":
            txt = raw.decode("utf-8")
            for h in reversed(rec["replacements"]):
                need(h["new"] in txt, f"source_edits reverse hunk missing in {rel}")
                txt = txt.replace(h["new"], h["old"], h.get("count", 1))
            need(sha256_bytes(txt.encode("utf-8")) == rec["sha256_recorded"], f"source_edits reverse diff hash mismatch: {rel}")
        elif kind == "opsec_sanitized":
            need(
                re.fullmatch(r"[0-9a-f]{64}", rec.get("sha256_recorded", "")) is not None,
                f"source_edits invalid sha256_recorded in {rel}",
            )
            need(rec["sha256_recorded"] != rec["sha256_published"], f"source_edits opsec_sanitized unchanged hash in {rel}")
        else:
            raise Failed(f"unknown edit kind {kind!r} in source_edits.json for {rel}")

    for rel, rec in regen.items():
        need(v.sha256(rel) == rec["sha256_published"], f"source_edits regenerated hash mismatch: {rel}")

    for rel, rec in newf.items():
        need(v.sha256(rel) == rec["sha256"], f"source_edits new hash mismatch: {rel}")

    return {"unchanged": len(unch), "edited": len(edit), "regenerated": len(regen), "new": len(newf)}


def _strip_lean_comments(src: str) -> str:
    no_blk = re.sub(r"/-.*?-/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    return re.sub(r"--[^\n]*", "", no_blk)


def _extract_public_theorems(src: str) -> list[str]:
    clean = _strip_lean_comments(src)
    space: list[str] = []
    out: list[str] = []
    for ln in clean.splitlines():
        if m := re.match(r"namespace (\S+)", ln):
            space.append(m.group(1))
        elif m := re.match(r"end (\S+)", ln):
            if space and space[-1] == m.group(1):
                space.pop()
        elif m := re.match(r"(?:@\[[^\]]*\] )?theorem (\S+)", ln):
            out.append(".".join([*space, m.group(1)]))
    return out


def check_lean_hygiene(v: FileView) -> dict[str, int]:
    pkg_info: dict[str, dict] = {}
    all_distinct_mods: dict[str, str] = {}
    all_distinct_thms: set[str] = set()
    certedit_thms: set[str] = set()
    msrtrim_thms: set[str] = set()
    msrprobe_theory_thms: set[str] = set()
    msrprobe_data_thms: set[str] = set()

    for pkg, allowed_import_re, want_mods, want_thms in (
        ("trim", r"Init|(MsrTrim|CertEdit)(\.\w+)*", EXPECTED_COUNTS["trim_modules"], EXPECTED_COUNTS["trim_theorems"]),
        ("probe", r"Init|(MsrProbe|MsrTrim|CertEdit)(\.\w+)*", EXPECTED_COUNTS["probe_modules"], EXPECTED_COUNTS["probe_theorems"]),
    ):
        base = f"lean/{pkg}"
        tc = v.read_text(f"{base}/lean-toolchain").strip()
        need(tc == "leanprover/lean4:v4.37.0", f"unexpected lean-toolchain in {base}: {tc!r}")
        man = v.read_json(f"{base}/lake-manifest.json")
        need(man.get("packages") == [], f"external packages present in {base}/lake-manifest.json")

        lean_files = [f for f in v.list_files(base) if f.endswith(".lean")]
        lib_mods: list[str] = []
        declared_thms: list[str] = []

        for rel in lean_files:
            sub = rel[len(base) + 1 :]
            raw = v.read_text(rel)
            clean = _strip_lean_comments(raw)
            m_forb = FORBIDDEN_RE.search(clean)
            if m_forb is not None:
                raise Failed(f"forbidden Lean token {m_forb.group(0)!r} in {rel}")
            for imp in re.findall(r"^import (\S+)", clean, re.M):
                need(re.fullmatch(allowed_import_re, imp) is not None, f"disallowed import {imp!r} in {rel}")

            if "/" in sub:
                mod = sub[:-5].replace("/", ".")
                lib_mods.append(mod)
                thms = _extract_public_theorems(raw)
                need(len(thms) == len(set(thms)), f"duplicate theorem in {rel}")
                declared_thms.extend(thms)
                h = v.sha256(rel)
                if mod in all_distinct_mods:
                    need(all_distinct_mods[mod] == h, f"shared module {mod} differs between trim and probe")
                else:
                    all_distinct_mods[mod] = h
                all_distinct_thms.update(thms)
                root_ns, leaf = mod.split(".", 1)
                if root_ns == "CertEdit":
                    certedit_thms.update(thms)
                elif root_ns == "MsrTrim":
                    msrtrim_thms.update(thms)
                elif root_ns == "MsrProbe":
                    if leaf in THEORY_MODS:
                        msrprobe_theory_thms.update(thms)
                    elif leaf in DATA_MODS:
                        msrprobe_data_thms.update(thms)
                    else:
                        raise Failed(f"unclassified MsrProbe module {mod}")

        for mod_leaf, want_sha in CERTEDIT_PINNED.items():
            got = v.sha256(f"{base}/CertEdit/{mod_leaf}.lean")
            need(got == want_sha, f"inherited CertEdit/{mod_leaf}.lean modified in {base}")

        need(len(lib_mods) == want_mods, f"{base}: expected {want_mods} library modules, got {len(lib_mods)}")
        need(len(declared_thms) == len(set(declared_thms)) == want_thms, f"{base}: expected {want_thms} theorems, got {len(declared_thms)}")

        audit_txt = _strip_lean_comments(v.read_text(f"{base}/Audit.lean"))
        audited = re.findall(r"^#print axioms (\S+)$", audit_txt, re.M)
        need(len(audited) == len(set(audited)), f"duplicate #print axioms in {base}/Audit.lean")
        need(set(audited) == set(declared_thms), f"Audit.lean parity mismatch in {base}: missing={len(set(declared_thms)-set(audited))} extra={len(set(audited)-set(declared_thms))}")
        pkg_info[pkg] = {"modules": len(lib_mods), "theorems": len(declared_thms), "audited": audited}

    for mod_leaf in SHARED_MSRTRIM:
        need(
            v.sha256(f"lean/trim/MsrTrim/{mod_leaf}.lean") == v.sha256(f"lean/probe/MsrTrim/{mod_leaf}.lean"),
            f"shared MsrTrim/{mod_leaf}.lean differs between trim and probe",
        )

    need(len(all_distinct_mods) == EXPECTED_COUNTS["distinct_modules"], f"distinct modules={len(all_distinct_mods)}")
    need(len(all_distinct_thms) == EXPECTED_COUNTS["distinct_theorems"], f"distinct theorems={len(all_distinct_thms)}")
    need(len(certedit_thms) == EXPECTED_COUNTS["imported_certedit_theorems"], f"CertEdit theorems={len(certedit_thms)}")
    need(len(msrtrim_thms) == EXPECTED_COUNTS["new_msrtrim_theorems"], f"MsrTrim theorems={len(msrtrim_thms)}")
    need(len(msrprobe_theory_thms) == EXPECTED_COUNTS["new_msrprobe_theory_theorems"], f"MsrProbe theory={len(msrprobe_theory_thms)}")
    need(len(msrprobe_data_thms) == EXPECTED_COUNTS["new_msrprobe_data_theorems"], f"MsrProbe data={len(msrprobe_data_thms)}")
    need(
        len(certedit_thms) + len(msrtrim_thms) + len(msrprobe_theory_thms) + len(msrprobe_data_thms) == len(all_distinct_thms),
        "anti-inflation partition mismatch",
    )
    return {
        "distinct_modules": len(all_distinct_mods),
        "distinct_theorems": len(all_distinct_thms),
        "imported_certedit": len(certedit_thms),
        "new_total": len(all_distinct_thms) - len(certedit_thms),
    }


def apply_first_block_op(txt: str, spec: dict) -> str:
    def fn(m: re.Match[str]) -> str:
        z = int(m.group(0), 16)
        op = spec["op"]
        if op == "or":
            z2 = z | int(spec["val"], 16)
        elif op == "or_shift":
            z2 = z | (int(spec["val"]) << int(spec["shift"]))
        elif op == "and_not_shift":
            z2 = z & ~(int(spec["val"]) << int(spec["shift"]))
        elif op == "rshift":
            z2 = z >> int(spec["shift"])
        else:
            raise Failed(f"unknown first_block op: {op}")
        return hex(z2)

    return re.sub(r"0x[0-9a-f]+", fn, txt, count=1)


def check_mutants_manifest(v: FileView) -> int:
    mj = v.read_json("lean_mutants.json")
    muts = mj.get("mutants", [])
    need(isinstance(muts, list), "lean_mutants.json mutants must be list")
    trim_n = sum(1 for m in muts if m.get("package") == "trim")
    probe_n = sum(1 for m in muts if m.get("package") == "probe")
    need(trim_n == EXPECTED_COUNTS["trim_mutants"] and probe_n == EXPECTED_COUNTS["probe_mutants"], f"mutant counts trim={trim_n} probe={probe_n}")
    for m in muts:
        rel = f"lean/{m['package']}/{m['file']}"
        txt = v.read_text(rel)
        if m["kind"] == "replace":
            need(txt.count(m["old"]) == 1 and m["new"] != m["old"], f"mutant {m['id']} target occurrence count != 1 in {rel}")
        elif m["kind"] == "first_block":
            new_txt = apply_first_block_op(txt, m)
            need(new_txt != txt, f"mutant {m['id']} made no change in {rel}")
        else:
            raise Failed(f"unknown mutant kind {m['kind']!r}")
    return len(muts)


def check_receipts_and_replays(v: FileView) -> dict[str, int]:
    rcpt = v.read_json("lean_verification_receipt.json")
    need(rcpt.get("disposition") == "VERIFIED" and rcpt.get("verdict") == "PASS", "bad receipt disposition/verdict")
    need(rcpt.get("exit_code") == 0 and rcpt.get("complete") is True, "bad receipt exit_code/complete")
    need(rcpt.get("leanchecker_fresh_pass") is True, "leanchecker_fresh_pass must be true")
    need(not rcpt.get("nonstandard_axioms") and not rcpt.get("forbidden_tokens_in_code"), "nonstandard axioms or forbidden tokens in receipt")
    need(set(rcpt.get("axioms_reported", [])) <= AXIOMS, "unexpected axiom in axioms_reported")
    td = rcpt["theorem_decomposition"]
    need(
        td["distinct_public_audited"] == 239
        and td["imported_certedit"] == 68
        and td["new_total"] == 171
        and td["new_msrtrim"] == 102
        and td["new_msrprobe_theory"] == 57
        and td["new_msrprobe_data"] == 12,
        "theorem_decomposition mismatch in lean_verification_receipt.json",
    )

    for pkg in ("trim", "probe"):
        pinfo = rcpt["packages"][pkg]
        for sub, want_sha in pinfo["files_sha256"].items():
            got = v.sha256(f"lean/{pkg}/{sub}")
            need(got == want_sha, f"receipt files_sha256 mismatch for lean/{pkg}/{sub}")

    regen = rcpt.get("replay_of_regenerated_probe", {})
    need(regen.get("status") == "complete" and regen.get("missing") == [], "regenerated probe receipt must have status='complete' and missing=[]")
    need(regen.get("regenerated_sha256") == v.sha256("lean/probe/MsrProbe/Qwen4Use.lean"), "regenerated Qwen4Use.lean SHA-256 mismatch in receipt")
    need(regen.get("check_fresh_dual_isa_settled") is True and regen.get("mutants_dual_isa_settled") is True, "regenerated probe check_fresh and mutants must both be settled Dual-ISA")

    pairs = [
        ("trim_check", "replays/trim_check_x86_64.json", "replays/trim_check_aarch64.json", 5461),
        ("trim_mutants", "replays/trim_mutants_x86_64.json", "replays/trim_mutants_aarch64.json", None),
        ("trim_fresh", "replays/trim_fresh_x86_64.json", "replays/trim_fresh_aarch64.json", None),
        ("probe_v100_check_fresh", "replays/probe_v100_check_fresh_x86_64.json", "replays/probe_v100_check_fresh_aarch64.json", 5747),
        ("probe_v100_mutants", "replays/probe_v100_mutants_x86_64.json", "replays/probe_v100_mutants_aarch64.json", None),
        ("probe_check", "replays/probe_check_x86_64.json", "replays/probe_check_aarch64.json", 5747),
        ("probe_mutants", "replays/probe_mutants_x86_64.json", "replays/probe_mutants_aarch64.json", None),
        ("probe_fresh", "replays/probe_fresh_x86_64.json", "replays/probe_fresh_aarch64.json", None),
        ("probe_replay", "replays/probe_replay_x86_64.json", "replays/probe_replay_aarch64.json", None),
    ]
    for label, fx, fa, want_nanoda in pairs:
        rx, ra = v.read_json(fx), v.read_json(fa)
        need(rx.get("verdict") == "PASS" and rx.get("complete") is True and rx.get("isa") == "x86_64", f"bad x86_64 replay {fx}")
        need(ra.get("verdict") == "PASS" and ra.get("complete") is True and ra.get("isa") == "aarch64", f"bad aarch64 replay {fa}")
        need(rx.get("cross_isa_digest") and rx["cross_isa_digest"] == ra.get("cross_isa_digest"), f"cross_isa_digest mismatch for {label}")
        if want_nanoda is not None:
            need(rx.get("nanoda_declarations") == want_nanoda and ra.get("nanoda_declarations") == want_nanoda, f"nanoda count mismatch for {label}")
            for side in (rx, ra):
                ax_map = side.get("digest_of", {}).get("axioms", {})
                need(all(set(axs) <= AXIOMS for axs in ax_map.values()), f"nonstandard axiom in {label}")
        if label == "probe_v100_check_fresh":
            q4_sha = v.sha256("lean/probe/MsrProbe/Qwen4Use.lean")
            need(rx["cross_isa_digest"] == regen["check_fresh_cross_isa_digest"], "probe_v100_check_fresh digest mismatch vs receipt")
            for side in (rx, ra):
                need(side.get("digest_of", {}).get("qwen4use_sha256") == q4_sha, "probe_v100_check_fresh qwen4use_sha256 mismatch")
                need(side.get("digest_of", {}).get("fresh") == "Audit", "probe_v100_check_fresh must verify --fresh Audit")
        elif label == "probe_v100_mutants":
            need(rx["cross_isa_digest"] == regen["mutants_cross_isa_digest"], "probe_v100_mutants digest mismatch vs receipt")
            need(rx.get("mutants_refused") == 33 and ra.get("mutants_refused") == 33, "probe_v100_mutants refused count != 33")
    return {"dual_isa_pairs": len(pairs), "replay_files": 2 * len(pairs)}


def check_data_and_results(v: FileView) -> dict[str, int]:
    exp = v.read_json("expected_output.json")
    models_j = v.read_json("engine/data/models.json")
    need(models_j.get("self") == exp["engine_self_test_digest"], "models.json self-test digest mismatch")

    # Verify lossless suite.json.xz decompresses to pinned SHA-256 and matches all 4 tok_*.json.xz files
    suite_raw = lzma.decompress(v.read_bytes("engine/data/suite.json.xz"))
    suite_sha = sha256_bytes(suite_raw)
    need(suite_sha == exp["suite_json_uncompressed_sha256"], f"suite.json.xz uncompressed sha mismatch: {suite_sha}")
    suite_j = json.loads(suite_raw.decode("utf-8"))
    need(len(suite_j["items"]) == exp["suite_item_count"], f"suite item count mismatch: {len(suite_j['items'])}")
    for m in ("olmoe", "qwen35", "qwen4", "glimmer"):
        tok_j = json.loads(lzma.decompress(v.read_bytes(f"engine/data/tok_{m}.json.xz")).decode("utf-8"))
        need(tok_j.get("suite") == suite_sha, f"tok_{m}.json.xz suite hash mismatch")

    # Verify pinned results file hashes
    for rel, want_sha in exp["results_files_sha256"].items():
        need(v.sha256(rel) == want_sha, f"results file hash mismatch: {rel}")

    res = v.read_json("results/RESULTS.json")
    sess = v.read_json("results/sessions.json")

    # Verify Lean Use.lean theorem bounds directly against RESULTS.json['limits'] (catches FIX-1 stale artifacts!)
    for mod_name, model_key, floors in (
        ("OlmoeUse", "olmoe", ("floor_4", "floor_2")),
        ("Qwen4Use", "qwen4", ("floor_4", "floor_2")),
        ("Qwen35Use", "qwen35", ("floor_2",)),
    ):
        spec = exp["lean_use_modules"][mod_name]
        lt = v.read_text(spec["file"])
        need(f"The totals are {spec['trivia_total']} for the trivia questions and {spec['core_total']} for the core texts." in lt,
             f"{mod_name} header totals mismatch")
        lims = {r["part_of_trivia_output"]: r for r in res[model_key]["limits"]}
        for fn in floors:
            part = 4 if fn == "floor_4" else 2
            fspec = spec[fn]
            m = re.search(
                rf"theorem {fn} \(S : Nat → Bool\) \(h : (\d+) ≤ taken S \(·\.1\) 0 \(bank data\)\) : (\d+) ≤ taken S \(·\.2\) 0 \(bank data\) := by\s+have h1 := floor_of_gain \(p := (\d+)\) \(q := (\d+)\) \(g := (\d+)\)",
                lt,
                re.S,
            )
            need(m is not None, f"could not parse {mod_name}.{fn}")
            tau, least, p, q, g = map(int, m.groups())
            need(
                (tau, least, p, q, g) == (fspec["tau"], fspec["least"], fspec["p"], fspec["q"], fspec["g"]),
                f"{mod_name}.{fn} theorem constants mismatch",
            )
            rlim = lims[1 / part]
            need(rlim["price"] == [p, q] and rlim["gain"] == g, f"{mod_name}.{fn} disagrees with RESULTS.json[{model_key}].limits")
            pct_calc = round(100 * least / spec["core_total"], 4)
            need(abs(pct_calc - round(100 * rlim["least_part_of_core_output"], 4)) <= 0.0002, f"{mod_name}.{fn} pct disagrees with RESULTS.json")

    # Verify key headline numbers directly against RESULTS.json & sessions.json
    hm = exp["headline_metrics"]
    q4 = res["qwen4"]
    gl = res["glimmer"]
    need(f"{q4['arms']['trivia-1']['trivia']['still_right']}/{q4['arms']['trivia-1']['trivia']['right_before']}" == hm["qwen4_trivia1_recalled"], "qwen4 trivia-1 recall mismatch")
    need(f"{gl['arms']['trivia-1']['trivia']['still_right']}/{gl['arms']['trivia-1']['trivia']['right_before']}" == hm["glimmer_trivia1_recalled"], "glimmer trivia-1 recall mismatch")
    need(q4["router"]["ties"]["choices"] == hm["qwen4_bf16_ties_choices"] and q4["router"]["ties"]["level_in_BF16"] == hm["qwen4_bf16_ties_count"], "qwen4 router ties mismatch")
    need(sess["agent_tokens"] == hm["qwen4_agent_session_tokens"], "sessions agent_tokens mismatch")
    need(sess["cuts_of_the_benchmark"]["agent"]["experts_cut"] == hm["qwen4_common_cut_experts"], "sessions common cut experts mismatch")
    need(sess["cuts_of_the_benchmark"]["agent"]["tokens_that_touch_a_cut_expert"] == hm["qwen4_agent_cut_session_touched_tokens"], "sessions agent cut touched tokens mismatch")

    # Verify all Python scripts parse cleanly in memory (no __pycache__ written)
    py_files = [f for f in v.list_files() if f.endswith(".py")]
    for pf in py_files:
        try:
            ast.parse(v.read_text(pf), filename=pf)
        except SyntaxError as exc:
            raise Failed(f"Python syntax error in {pf}: {exc}") from exc
    return {"suite_items": len(suite_j["items"]), "py_files_parsed": len(py_files)}


def run_in_memory_controls(base: FileView) -> list[str]:
    """Run >= 30 genuine single-fault damaged-copy negative controls purely in memory."""
    refused: list[str] = []

    def must_refuse(name: str, check_fn, overrides: dict[str, bytes | None]) -> None:
        dv = FileView(base.root, overrides)
        try:
            check_fn(dv)
        except (Failed, Missing):
            refused.append(name)
            return
        raise Failed(f"NEGATIVE CONTROL MISSED: {name} was accepted")

    def mutate_text(rel: str, fn) -> dict[str, bytes]:
        old = base.read_text(rel)
        new = fn(old)
        need(new != old, f"control setup did not mutate {rel}")
        return {rel: new.encode("utf-8")}

    def mutate_json(rel: str, fn) -> dict[str, bytes]:
        obj = base.read_json(rel)
        fn(obj)
        return {rel: (json.dumps(obj, indent=1) + "\n").encode("utf-8")}

    # 1-4: SHA256SUMS integrity controls
    must_refuse("sha256sums_missing_file", check_sha256sums, {"LICENSE": None})
    must_refuse("sha256sums_corrupted_byte", check_sha256sums, {"LICENSE": base.read_bytes("LICENSE") + b"X"})
    must_refuse("sha256sums_unhashed_stray", check_sha256sums, {"stray_unhashed.txt": b"oops\n"})
    must_refuse("sha256sums_malformed_line", check_sha256sums, {"SHA256SUMS": b"not_a_hash  LICENSE\n" + base.read_bytes("SHA256SUMS")})

    # 5-15: Lean hygiene, purity, inheritance, and Audit.lean parity controls
    must_refuse("lean_sorry_injected", check_lean_hygiene, mutate_text("lean/trim/MsrTrim/Agent.lean", lambda s: s + "\ntheorem bad : False := by sorry\n"))
    must_refuse("lean_custom_axiom", check_lean_hygiene, mutate_text("lean/probe/MsrProbe/Choice.lean", lambda s: s + "\naxiom badAx : False\n"))
    must_refuse("lean_native_decide", check_lean_hygiene, mutate_text("lean/probe/MsrProbe/Ties.lean", lambda s: s + "\ntheorem badND : true = true := by native_decide\n"))
    must_refuse("lean_forbidden_mathlib_import", check_lean_hygiene, mutate_text("lean/trim/MsrTrim/Worlds.lean", lambda s: "import Mathlib\n" + s))
    must_refuse("lean_external_pkg_in_manifest", check_lean_hygiene, mutate_json("lean/trim/lake-manifest.json", lambda d: d["packages"].append({"name": "mathlib"})))
    must_refuse("lean_wrong_toolchain", check_lean_hygiene, {"lean/probe/lean-toolchain": b"leanprover/lean4:v4.36.0\n"})
    must_refuse("lean_modified_inherited_certedit", check_lean_hygiene, mutate_text("lean/trim/CertEdit/Field.lean", lambda s: s + "\n-- tampered\n"))
    must_refuse("lean_diverged_shared_msrtrim", check_lean_hygiene, mutate_text("lean/probe/MsrTrim/Route.lean", lambda s: s + "\n-- tampered\n"))
    must_refuse("lean_audit_missing_theorem", check_lean_hygiene, mutate_text("lean/trim/Audit.lean", lambda s: "\n".join(s.splitlines()[:-1]) + "\n"))
    must_refuse("lean_audit_duplicate_theorem", check_lean_hygiene, mutate_text("lean/probe/Audit.lean", lambda s: s + s.splitlines()[-1] + "\n"))
    must_refuse("lean_audit_extra_theorem", check_lean_hygiene, mutate_text("lean/trim/Audit.lean", lambda s: s + "#print axioms MsrTrim.Ghost\n"))

    # 16-20: Receipt & Dual-ISA replay controls
    must_refuse("receipt_nonstandard_axiom", check_receipts_and_replays, mutate_json("lean_verification_receipt.json", lambda d: d["nonstandard_axioms"].append("badAx")))
    must_refuse("receipt_bad_theorem_count", check_receipts_and_replays, mutate_json("lean_verification_receipt.json", lambda d: d["theorem_decomposition"].__setitem__("distinct_public_audited", 348)))
    must_refuse("replay_trim_cross_isa_mismatch", check_receipts_and_replays, mutate_json("replays/trim_check_aarch64.json", lambda d: d.__setitem__("cross_isa_digest", "0" * 64)))
    must_refuse("replay_probe_cross_isa_mismatch", check_receipts_and_replays, mutate_json("replays/probe_replay_aarch64.json", lambda d: d.__setitem__("cross_isa_digest", "f" * 64)))
    must_refuse("replay_probe_fresh_fail_verdict", check_receipts_and_replays, mutate_json("replays/probe_fresh_x86_64.json", lambda d: d.__setitem__("verdict", "FAIL")))
    must_refuse("replay_nanoda_decl_count_mismatch", check_receipts_and_replays, mutate_json("replays/trim_check_x86_64.json", lambda d: d.__setitem__("nanoda_declarations", 5460)))

    # 21-30: Data, Use.lean parity, mutants, source_edits, assets, and headline metrics controls
    must_refuse("qwen4use_stale_floor2_mismatch", check_data_and_results, mutate_text("lean/probe/MsrProbe/Qwen4Use.lean", lambda s: s.replace("4200206417", "4201986363")))
    must_refuse("olmoeuse_floor4_mismatch", check_data_and_results, mutate_text("lean/probe/MsrProbe/OlmoeUse.lean", lambda s: s.replace("1000911241", "1000911242")))
    must_refuse("qwen35use_floor2_mismatch", check_data_and_results, mutate_text("lean/probe/MsrProbe/Qwen35Use.lean", lambda s: s.replace("10178705019", "10178705020")))
    must_refuse("mutants_broken_target_snippet", check_mutants_manifest, mutate_json("lean_mutants.json", lambda d: d["mutants"][0].__setitem__("old", "NONEXISTENT_SNIPPET_XYZ")))
    must_refuse("source_edits_bad_reverse_hash", check_source_edits, mutate_json("source_edits.json", lambda d: d["edited"]["engine/data/suite.json.xz"].__setitem__("sha256_recorded", "0" * 64)))
    must_refuse("assets_sha256_mismatch", check_assets_manifest, {"assets.sha256": b"0" * 64 + b"  recorded-replay-v1.0.0.tar\n"})
    tok_q4 = json.loads(lzma.decompress(base.read_bytes("engine/data/tok_qwen4.json.xz")).decode("utf-8"))
    tok_q4["suite"] = "0" * 64
    must_refuse("tok_qwen4_suite_hash_mismatch", check_data_and_results, {"engine/data/tok_qwen4.json.xz": lzma.compress(json.dumps(tok_q4).encode("utf-8"))})
    must_refuse("results_qwen4_recall_tampered", check_data_and_results, mutate_json("results/RESULTS.json", lambda d: d["qwen4"]["arms"]["trivia-1"]["trivia"].__setitem__("still_right", 52)))
    must_refuse("sessions_agent_cut_tampered", check_data_and_results, mutate_json("results/sessions.json", lambda d: d["cuts_of_the_benchmark"]["agent"].__setitem__("tokens_that_touch_a_cut_expert", 0)))
    must_refuse("models_json_selftest_tampered", check_data_and_results, mutate_json("engine/data/models.json", lambda d: d.__setitem__("self", "0000000000000000")))

    need(len(refused) >= 26, f"expected >= 26 refused controls, got {len(refused)}")
    return refused


def run_all(root: Path = ROOT, verbose: bool = True) -> dict:
    t0 = time.monotonic()
    v = FileView(root)
    listed = check_sha256sums(v)
    assets = check_assets_manifest(v)
    se = check_source_edits(v)
    lean = check_lean_hygiene(v)
    mut_n = check_mutants_manifest(v)
    rcpt = check_receipts_and_replays(v)
    data = check_data_and_results(v)
    refused = run_in_memory_controls(v)
    wall = round(time.monotonic() - t0, 2)
    summary = {
        "verdict": "PASS",
        "sha256sums_files": len(listed),
        "companion_assets_pinned": len(assets),
        "source_edits": se,
        "lean": lean,
        "mutants_validated": mut_n,
        "receipts": rcpt,
        "data": data,
        "damaged_copy_controls_refused": len(refused),
        "refused_controls": refused,
        "wall_s": wall,
    }
    if verbose:
        print(
            f"PASS verify_all.py: {len(listed)} hashed files, "
            f"{lean['distinct_theorems']} distinct Lean theorems ({lean['imported_certedit']} imported + {lean['new_total']} new across {lean['distinct_modules']} modules), "
            f"{mut_n} mutants validated, {rcpt['dual_isa_pairs']} Dual-ISA receipt pairs, "
            f"{len(refused)}/{len(refused)} damaged-copy controls refused in {wall:.2f} s",
            flush=True,
        )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", metavar="FILE", type=Path, help="optional JSON report output path")
    args = ap.parse_args()
    if args.out is not None and not args.out.expanduser().resolve().parent.is_dir():
        print(f"ERROR: --out parent directory does not exist: {args.out.parent}", file=sys.stderr)
        return 2
    try:
        summary = run_all(ROOT, verbose=True)
        if args.out is not None:
            args.out.expanduser().resolve().write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        return 0
    except Missing as exc:
        print(f"MISSING: {exc}", file=sys.stderr)
        return 2
    except Failed as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
