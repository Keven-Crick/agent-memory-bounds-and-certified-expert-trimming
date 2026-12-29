#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Full read-only offline verifier: verify_all + companion-asset NumPy/C++20 replay + live Lean 4.37.0 replay.

Usage:
    python3 -I -B verify.py                                                # fast verify_all.py checks
    python3 -I -B verify.py --assets DIR                                   # + full recorded replay & byte-exact Use.lean parity
    python3 -I -B verify.py --with-lean --pkg trim [--toolchain DIR]       # + Lean 4.37.0 build, --fresh Audit, controls, 26 mutants
    python3 -I -B verify.py --with-lean --pkg probe [--toolchain DIR]      # + Lean 4.37.0 build, --fresh Audit, controls, 33 mutants
    python3 -I -B verify.py --assets DIR --with-lean --pkg all [--toolchain DIR]

Read-only safe: nothing is written inside this repository directory (can be 0555/0444 and invoked from /).
Exit codes: 0 = PASS, 1 = check failed, 2 = missing tool/asset, bad CLI args, or damaged copy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows portability
    _resource = None

_spec = importlib.util.spec_from_file_location("verify_all", Path(__file__).resolve().with_name("verify_all.py"))
va = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(va)
ROOT, need, Failed, Missing = va.ROOT, va.need, va.Failed, va.Missing

CLEAN_LEAN_ENV_VARS = ("ELAN_TOOLCHAIN", "LEAN_PATH", "LEAN_SYSROOT", "LEAN_SRC_PATH")
PKG_META = {
    "trim": {"root_mod": "MsrTrim", "theorems": 170, "corrupt_olean": "MsrTrim/Storage.olean", "corrupt_mod": "MsrTrim.Storage"},
    "probe": {"root_mod": "MsrProbe", "theorems": 178, "corrupt_olean": "MsrProbe/Choice.olean", "corrupt_mod": "MsrProbe.Choice"},
}

PLANTED_FALSE_SRC = """import Lean
open Lean Elab Command
run_cmd liftCoreM <| withOptions (debug.skipKernelTC.set · true) <|
  addDecl (.thmDecl { name := `planted, levelParams := [], type := mkConst ``False, value := mkConst ``True.intro })
"""


def _say(t0: float, msg: str) -> None:
    print(f"[{time.monotonic() - t0:6.1f} s] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _writable_copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    for cur, dirs, files in os.walk(dst):
        os.chmod(cur, 0o700)
        for f in files:
            p = Path(cur) / f
            mode = 0o700 if os.access(p, os.X_OK) else 0o600
            os.chmod(p, mode)
    return dst


def _clean_rmtree(path: Path) -> None:
    if not path.exists():
        return
    for cur, _dirs, files in os.walk(path):
        try:
            os.chmod(cur, 0o700)
        except OSError:
            pass
        for f in files:
            try:
                os.chmod(os.path.join(cur, f), 0o600)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def _safe_set_nofile_limit() -> None:
    if _resource is None or not hasattr(_resource, "RLIMIT_NOFILE"):
        return
    try:
        soft, hard = _resource.getrlimit(_resource.RLIMIT_NOFILE)
        if soft < 2048 and (hard == _resource.RLIM_INFINITY or hard >= 2048):
            _resource.setrlimit(_resource.RLIMIT_NOFILE, (2048, hard))
    except (OSError, ValueError):
        pass


def _resolve_pkgs(raw_pkgs: list[str] | None) -> list[str]:
    if not raw_pkgs or "all" in raw_pkgs:
        return ["trim", "probe"]
    out: list[str] = []
    for p in raw_pkgs:
        need(p in ("trim", "probe", "all"), f"unknown --pkg {p!r}; expected trim, probe, or all", Missing)
        if p not in out:
            out.append(p)
    return out


def _validate_out_path(out_path: Path | None) -> Path | None:
    if out_path is None:
        return None
    resolved = out_path.expanduser().resolve()
    need(resolved.parent.is_dir(), f"--out parent directory does not exist: {resolved.parent}", Missing)
    return resolved


def _validate_assets_upfront(assets_dir: Path | None) -> tuple[Path, str] | None:
    if assets_dir is None:
        return None
    ad = assets_dir.expanduser().resolve()
    need(ad.is_dir(), f"--assets directory does not exist: {ad}", Missing)
    assets_manifest = ROOT / "assets.sha256"
    need(assets_manifest.is_file(), "missing file: assets.sha256", Missing)
    try:
        raw_lines = [ln.strip() for ln in assets_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError as exc:
        raise Missing(f"cannot read assets.sha256: {exc}") from exc
    need(len(raw_lines) == 1, "expected exactly 1 pinned asset in assets.sha256", Failed)
    want_sha, fname = raw_lines[0].split(None, 1)
    tar_path = ad / fname.strip()
    need(tar_path.is_file(), f"companion release asset missing: {tar_path}", Missing)
    got_sha = _sha256_file(tar_path)
    need(got_sha == want_sha, f"companion asset SHA-256 mismatch for {tar_path}: got {got_sha} want {want_sha}", Failed)
    # Also verify numpy and g++ upfront so missing tools fail closed immediately with exit 2
    try:
        import numpy  # noqa: F401
    except ImportError as exc:
        raise Missing(f"--assets replay requires numpy: {exc}") from exc
    cc = shutil.which("g++")
    need(cc is not None and os.access(cc, os.X_OK), "--assets replay requires an executable g++ (C++20 compiler)", Missing)
    return tar_path, want_sha


def _validate_toolchain_upfront(toolchain_arg: str | None, threads: int) -> tuple[dict[str, str], Path, str]:
    """Strictly validate Lean 4.37.0 toolchain upfront (< 0.5 s fail-closed exit 2)."""
    env = dict(os.environ, NO_COLOR="1", PYTHONDONTWRITEBYTECODE="1", LEAN_NUM_THREADS=str(threads))
    for k in CLEAN_LEAN_ENV_VARS:
        env.pop(k, None)

    if toolchain_arg is not None:
        tc = Path(toolchain_arg).expanduser().resolve()
        need(tc.is_dir(), f"--toolchain directory does not exist: {tc}", Missing)
        tc_bin = (tc / "bin") if (tc / "bin").is_dir() else tc
        lean_exe = tc_bin / "lean"
        lake_exe = tc_bin / "lake"
        need(lean_exe.is_file() and os.access(lean_exe, os.X_OK), f"--toolchain lacks executable lean: {lean_exe}", Missing)
        need(lake_exe.is_file() and os.access(lake_exe, os.X_OK), f"--toolchain lacks executable lake: {lake_exe}", Missing)
        env["PATH"] = str(tc_bin) + os.pathsep + env.get("PATH", "")
        lean_cmd = str(lean_exe)
        lake_cmd = str(lake_exe)
    else:
        lean_found = shutil.which("lean", path=env.get("PATH", ""))
        lake_found = shutil.which("lake", path=env.get("PATH", ""))
        need(lean_found is not None and os.access(lean_found, os.X_OK), "executable `lean` not found on PATH; pass --toolchain DIR", Missing)
        need(lake_found is not None and os.access(lake_found, os.X_OK), "executable `lake` not found on PATH; pass --toolchain DIR", Missing)
        lean_cmd = lean_found
        lake_cmd = lake_found

    # Probe lean --version and lean --print-prefix inside a temp dir containing lean-toolchain
    tc_file = ROOT / "lean/trim/lean-toolchain"
    need(tc_file.is_file(), "missing file: lean/trim/lean-toolchain", Missing)
    probe_dir = Path(tempfile.mkdtemp(prefix="agent_trim_tc_probe_"))
    try:
        try:
            shutil.copy2(tc_file, probe_dir / "lean-toolchain")
        except OSError as exc:
            raise Missing(f"cannot read lean/trim/lean-toolchain: {exc}") from exc
        try:
            ver = subprocess.run([lean_cmd, "--version"], cwd=probe_dir, env=env, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise Missing(f"failed to execute lean ({lean_cmd}): {exc}") from exc
        need(ver.returncode == 0 and "version 4.37.0" in ver.stdout, f"requires Lean 4.37.0; got rc={ver.returncode}: {(ver.stdout + ver.stderr).strip()[:200]}", Missing)

        try:
            pref = subprocess.run([lean_cmd, "--print-prefix"], cwd=probe_dir, env=env, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise Missing(f"failed to run lean --print-prefix: {exc}") from exc
        prefix_str = pref.stdout.strip()
        need(pref.returncode == 0 and prefix_str and Path(prefix_str).is_dir(), f"invalid lean --print-prefix: {(pref.stdout + pref.stderr).strip()[:200]}", Missing)
        prefix = Path(prefix_str).resolve()

        try:
            lk = subprocess.run([lake_cmd, "--version"], cwd=probe_dir, env=env, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise Missing(f"failed to execute lake ({lake_cmd}): {exc}") from exc
        need(lk.returncode == 0, f"lake --version failed: {(lk.stdout + lk.stderr).strip()[:200]}", Missing)

        lc_bin = prefix / "bin/leanchecker"
        if not (lc_bin.is_file() and os.access(lc_bin, os.X_OK)):
            lc_path = shutil.which("leanchecker", path=env.get("PATH", ""))
            need(lc_path is not None and os.access(lc_path, os.X_OK), f"leanchecker not found in {prefix / 'bin'} or PATH", Missing)
        return env, prefix, ver.stdout.strip()
    finally:
        _clean_rmtree(probe_dir)


def _run_py(cwd: Path, env: dict[str, str], *args: str) -> tuple[int, str]:
    p = subprocess.run([sys.executable, "-I", "-B", *args], cwd=cwd, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def _recount_prefix_bug(E: Path, R: Path, work: Path) -> tuple[int, int]:
    """Reproduce the (33, 0) historical first-pass prefix-bug recount from sanitized batch args."""
    import numpy as np

    saved_path = list(sys.path)
    sys.path.insert(0, str(E))
    try:
        spec = importlib.util.spec_from_file_location("_agent_trim_probe_mod", E / "probe.py")
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        I, K = probe.load("qwen4")
        base = np.load(R / "base_qwen4.npz")
        right = {int(i) for i, o in zip(base["0.item"], base["0.right"]) if o == 1}
        numbers = lambda t: {k: int(v) for k, v in (x.split(":") for x in t.split(",") if x)}
        look = lambda items: (
            lambda known: [i for i, x in enumerate(I) if x["suite"] == "lookup" and x["key"] in known]
        )({I[i]["key"] for i in items if I[i]["suite"] == "trivia" and i in right})
        touched, early = [], []

        def in_one_block(items):
            T = probe.Texts(work / "blocks.arr", K, I, items, "qwen4")
            n = np.diff(T.start)
            block, rows, k = [], 0, -1
            for s in n:
                if k < 0 or rows + s > 192:
                    k += 1
                    rows = 0
                block.append(k)
                rows += int(s)
            return [items[j] for j in range(len(items)) if T.prefix[T.pre + j] >= 0 and block[T.pre + j] == block[int(T.prefix[T.pre + j])]]

        run_args = json.loads((R / "qwen4_base_run_args.json").read_text(encoding="utf-8"))
        for r in run_args:
            a = r.get("args", {})
            if r.get("stage") != "base" or "look9" in r.get("name", ""):
                continue
            if "first" in a:
                continue
            part, of = map(int, a.get("part", "0/1").split("/"))
            most, skip = numbers(a.get("most", "")), numbers(a.get("skip", ""))
            items = [i for i, x in enumerate(I) if x["suite"] != "lookup" and skip.get(x["suite"], 0) <= x["n"] < most.get(x["suite"], 10**9)][part::of]
            touched += in_one_block(items)
            if of == 4:
                early += items
            else:
                touched += in_one_block(look(items))
        touched += in_one_block(look(early))
        return sum(I[i]["suite"] == "lookup" for i in set(touched)), sum(I[i]["suite"] != "lookup" for i in set(touched))
    finally:
        sys.path[:] = saved_path


def run_assets_replay(tar_path: Path, work: Path, t0: float) -> dict:
    import numpy as np

    exp = json.loads((ROOT / "expected_output.json").read_text(encoding="utf-8"))
    rec_root = work / "asset_unpacked"
    rec_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        for m in tf:
            need(m.isfile() and not m.name.startswith("/") and ".." not in Path(m.name).parts, f"unsafe archive member: {m.name}")
            dst = rec_root / m.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("wb") as fh:
                shutil.copyfileobj(tf.extractfile(m), fh)

    listed = dict(reversed(ln.split("  ", 1)) for ln in (rec_root / "RECORDED.SHA256SUMS").read_text(encoding="utf-8").splitlines() if ln.strip())
    found = {p.relative_to(rec_root).as_posix(): _sha256_file(p) for p in rec_root.rglob("*") if p.is_file() and p.name != "RECORDED.SHA256SUMS"}
    need(listed == found, f"RECORDED.SHA256SUMS mismatch inside {tar_path.name}")
    _say(t0, f"unpacked companion asset ({len(found)} verified files)")

    E = _writable_copy(ROOT / "engine", work / "engine")
    S = _writable_copy(ROOT / "results", work / "results")
    R = rec_root / "recorded"
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    dig: dict[str, object] = {}

    # 1. C++20 deterministic engine compile + self-test
    isa = platform.machine()
    flags = ["-std=c++20", "-O3", "-ffp-contract=off", "-fno-math-errno", "-Wall", "-Wextra"]
    if isa == "aarch64":
        flags.append("-march=armv8.2-a+fp16+dotprod")
    elif isa in ("x86_64", "AMD64"):
        flags.append("-march=x86-64-v3")
    trim_bin = work / "trim"
    p = subprocess.run(["g++", *flags, "-o", str(trim_bin), str(E / "src/trim.cpp")], capture_output=True, text=True)
    need(p.returncode == 0 and "warning" not in p.stderr.lower(), f"C++20 engine compile failed/warned: {p.stderr[-400:]}")
    p = subprocess.run([str(trim_bin), "self"], capture_output=True, text=True)
    need(p.returncode == 0 and p.stdout.strip(), f"engine self-test failed: {(p.stdout + p.stderr)[-400:]}")
    s_out = json.loads(p.stdout.splitlines()[-1])
    pin_self = exp["engine_self_test_digest"]
    need(s_out.get("failed") == 0 and s_out.get("digest") == pin_self, f"engine self-test mismatch: {s_out}")
    dig["engine"] = s_out["digest"]
    _say(t0, f"C++20 engine compiled warning-free & self-test PASS (digest={pin_self})")

    # 2. Cut selection replay for all 4 models
    want: dict[str, tuple[str, str]] = {}
    for ln in (R / "cuts.txt").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        m, arms, n = ln.split()
        want[m] = (arms, n)
        w = work / f"c_{m}"
        w.mkdir()
        rc, out = _run_py(w, env, str(E / "probe.py"), "stage=choose", f"model={m}", f"bases={R / f'base_{m}.npz'}", f"arms={arms}", f"n={n}", "out=o.json")
        need(rc == 0, f"stage=choose failed for {m}: {out[-400:]}")
        x, y = np.load(w / "cuts.npz"), np.load(R / f"cuts_{m}.npz")
        same = {"item", "right", "names"} < set(y.files) <= set(x.files) and all(x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k]) for k in y.files)
        need(same, f"recomputed cuts_{m}.npz differs from recorded")
        dig[f"cuts.{m}"] = json.loads((w / "o.json").read_text(encoding="utf-8"))["digest"]
    _say(t0, "4/4 model cut tables reproduced bit-for-bit")

    # 3. report.py --check & sessions.py --check
    rc, out = _run_py(work, env, str(E / "tools/report.py"), f"data={R}", f"out={S}", "--check")
    need(rc == 0, f"report.py --check failed: {out[-400:]}")
    dig["results"] = _sha256_file(S / "RESULTS.json")

    rc, out = _run_py(work, env, str(E / "tools/sessions.py"), f"routes={R / 'routes_qwen4.npz'}", f"cuts={R / 'cuts_qwen4.npz'}", f"leads={R / 'leads_qwen4.npz'}", f"out={S / 'sessions.json'}", "--check")
    need(rc == 0, f"sessions.py --check failed: {out[-400:]}")
    dig["sessions"] = _sha256_file(S / "sessions.json")
    _say(t0, "report.py (RESULTS.json + tables.md) and sessions.py reproduced bit-for-bit")

    # 4. Certificate checks (check_cert.py some=1) + 7/7 corruptions each
    for ln in (R / "certificates.txt").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        f, z, c = ln.split()
        rc, out = _run_py(work, env, str(E / "tools/check_cert.py"), f"lean={ROOT / 'lean/probe/MsrProbe' / f}", f"scores={R / z}", f"cuts={R / c}", "some=1")
        need(rc == 0 and "MISSED" not in out and out.count("noticed ") == 7, f"check_cert.py failed for {f}: {out[-400:]}")
        dig[f"cert.{f}"] = out
    _say(t0, "3/3 certificate modules verified against recorded scores (0 faults, 7/7 corruptions each)")

    # 5. BF16 router tie & weight-drift check
    rc, out = _run_py(work, env, str(E / "tools/router.py"), f"scores={R / 'scores_qwen4.npz'}", f"cuts={R / 'cuts_qwen4_own.npz'}")
    need(rc == 0, f"router.py failed: {out[-400:]}")
    q = json.loads(out)
    need(q["ties"]["level_in_BF16"] > q["ties"]["level_in_binary32"] and q["weights"]["choices"] == q["ties"]["choices"], f"router.py unexpected output: {q}")
    dig["router"] = out

    # 6. First-pass prefix-bug recount (33, 0)
    n_lk, n_oth = _recount_prefix_bug(E, R, work)
    need((n_lk, n_oth) == (33, 0), f"prefix-bug recount mismatch: got {(n_lk, n_oth)}, want (33, 0)")
    dig["engine_error"] = [n_lk, n_oth]
    _say(t0, "BF16 router check and (33, 0) first-pass prefix-bug recount PASS")

    # 7. Cross-ISA replay digest parity check
    cross_digest = hashlib.sha256(json.dumps(dig, sort_keys=True).encode()).hexdigest()
    need(cross_digest == exp["replay_cross_isa_digest"], f"replay cross_isa_digest mismatch: got {cross_digest} want {exp['replay_cross_isa_digest']}")
    _say(t0, f"replay cross_isa_digest MATCH ({cross_digest[:16]}...)")

    # 8. Strict byte-for-byte make_lean.py bank regeneration parity on OlmoeUse, Qwen4Use, Qwen35Use!
    use_dir = work / "use_regen"
    use_dir.mkdir()
    use_parity: dict[str, str] = {}
    for model, mod_file in (("olmoe", "OlmoeUse.lean"), ("qwen4", "Qwen4Use.lean"), ("qwen35", "Qwen35Use.lean")):
        out_lean = use_dir / mod_file
        rc, out = _run_py(work, env, str(E / "tools/make_lean.py"), "bank", f"model={model}", f"bases={R / f'base_{model}.npz'}", f"out={out_lean}")
        need(rc == 0, f"make_lean.py bank failed for {model}: {out[-400:]}")
        got_bytes = out_lean.read_bytes()
        want_bytes = (ROOT / "lean/probe/MsrProbe" / mod_file).read_bytes()
        need(got_bytes == want_bytes, f"BYTE PARITY MISMATCH between regenerated {mod_file} and repro/lean/probe/MsrProbe/{mod_file}")
        use_parity[mod_file] = hashlib.sha256(got_bytes).hexdigest()
    _say(t0, "3/3 Lean Use modules (OlmoeUse, Qwen4Use, Qwen35Use) regenerated 100% byte-for-byte identical")

    # 9. Negative mutation controls on replay
    m = "olmoe"
    _arms, n_str = want[m]
    w_chg = work / "ctrl_changed"
    w_chg.mkdir()
    b = dict(np.load(R / f"base_{m}.npz"))
    for k in b:
        if k.startswith("use.") and k != "use.gap":
            b[k] = b[k].copy()
            b[k][:, 0] = b[k][:, 0, ::-1]
    np.savez(w_chg / "base.npz", **b)
    rc, out = _run_py(w_chg, env, str(E / "probe.py"), "stage=choose", f"model={m}", "bases=base.npz", "arms=trivia-10", f"n={n_str}", "out=o.json")
    need(rc == 0 and not np.array_equal(np.load(w_chg / "cuts.npz")["cut.trivia-10"], np.load(R / f"cuts_{m}.npz")["cut.trivia-10"]), "control 1 missed: reversing layer-0 use did not alter cuts")

    w_flip = work / "ctrl_flip"
    shutil.copytree(R, w_flip)
    af = w_flip / f"arms_{m}_p_trivia.npz"
    z = dict(np.load(af))
    j = int(np.flatnonzero(z["right"] & z["trivia-10.right"])[0])
    q_top = z["trivia-10.top"] = z["trivia-10.top"].copy()
    q_top[np.searchsorted(z["text"], j)] += 1
    np.savez_compressed(af, **z)
    rc, out = _run_py(work, env, str(E / "tools/report.py"), f"data={w_flip}", f"out={S}", "--check")
    need(rc == 1 and "DIFFER" in out, f"control 2 missed: flipping one top-1 token was not detected: rc={rc} {out[-200:]}")
    _say(t0, "2/2 replay mutation controls refused cleanly")

    return {
        "asset_files": len(found),
        "engine_self_test_digest": pin_self,
        "replay_cross_isa_digest": cross_digest,
        "use_lean_byte_parity": use_parity,
        "prefix_bug_recount": [n_lk, n_oth],
        "replay_controls_refused": 2,
    }


def _run_lean_pkg(pkg_name: str, work: Path, env: dict[str, str], skip_controls: bool, t0: float) -> dict:
    meta = PKG_META[pkg_name]
    root_mod = meta["root_mod"]
    pkg = _writable_copy(ROOT / f"lean/{pkg_name}", work / f"lean_{pkg_name}")
    secs: dict[str, float] = {}

    def run_step(step_name: str, cmd: list[str], cwd: Path = pkg, extra_env: dict[str, str] | None = None) -> str:
        t1 = time.monotonic()
        e = env if extra_env is None else dict(env, **extra_env)
        p = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True)
        secs[step_name] = round(time.monotonic() - t1, 2)
        need(p.returncode == 0, f"{pkg_name}/{step_name} failed (rc={p.returncode}): {(p.stdout + p.stderr)[-1200:]}")
        return p.stdout + p.stderr

    # 1. Warning-free build
    _say(t0, f"lean/{pkg_name}: lake --wfail build {root_mod} Audit")
    b_out = run_step("build", ["lake", "--wfail", "build", root_mod, "Audit"])
    need("warning" not in b_out.lower(), f"warnings in {pkg_name} build: {b_out[-500:]}")

    # 2. Axiom audit
    _say(t0, f"lean/{pkg_name}: verifying all {meta['theorems']} #print axioms")
    a_out = run_step("axioms", ["lake", "env", "lean", "-DwarningAsError=true", "Audit.lean"])
    names = re.findall(r"^#print axioms (\S+)$", (pkg / "Audit.lean").read_text(encoding="utf-8"), re.M)
    got = {
        m[0]: sorted(a.strip() for a in m[1].split(",") if a.strip())
        for m in re.findall(r"'(\S+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)", a_out)
    }
    need(len(names) == meta["theorems"] and set(got) == set(names), f"{pkg_name}: audited theorem mismatch ({len(got)} vs {meta['theorems']})")
    need(all(set(axs) <= va.AXIOMS for axs in got.values()), f"{pkg_name}: nonstandard axiom detected")

    # 3. Full kernel replay: lake env leanchecker -v --fresh Audit
    _say(t0, f"lean/{pkg_name}: lake env leanchecker -v --fresh Audit")
    run_step("leanchecker_fresh_audit", ["lake", "env", "leanchecker", "-v", "--fresh", "Audit"])

    # 4. Planted-False (debug.skipKernelTC) & corrupted-.olean refusal probes
    refused: list[str] = []
    pf_lean = pkg / "PlantedFalse.lean"
    pf_olean = pkg / ".lake/build/lib/lean/PlantedFalse.olean"
    try:
        pf_lean.write_text(PLANTED_FALSE_SRC, encoding="utf-8")
        pf_build = subprocess.run(
            ["lake", "env", "lean", "-o", str(pf_olean), str(pf_lean)],
            cwd=pkg,
            env=env,
            capture_output=True,
            text=True,
        )
        need(pf_build.returncode == 0, f"{pkg_name}: could not compile PlantedFalse probe: {(pf_build.stdout + pf_build.stderr)[-400:]}")
        pf_chk = subprocess.run(
            ["lake", "env", "leanchecker", "PlantedFalse"],
            cwd=pkg,
            env=env,
            capture_output=True,
            text=True,
        )
        need(pf_chk.returncode != 0, f"{pkg_name}: leanchecker ACCEPTED PlantedFalse probe!")
        refused.append("planted_false_skipKernelTC")
    finally:
        for p_tmp in (pf_lean, pf_olean):
            if p_tmp.exists():
                p_tmp.unlink()

    bad_dir = _writable_copy(pkg, work / f"corrupt_{pkg_name}")
    ol = bad_dir / ".lake/build/lib/lean" / meta["corrupt_olean"]
    need(ol.is_file(), f"missing built olean {ol}")
    raw = bytearray(ol.read_bytes())
    raw[-16:] = bytes(b ^ 0xFF for b in raw[-16:])
    ol.write_bytes(bytes(raw))
    c_chk = subprocess.run(["lake", "env", "leanchecker", meta["corrupt_mod"]], cwd=bad_dir, env=env, capture_output=True, text=True)
    need(c_chk.returncode != 0, f"{pkg_name}: leanchecker ACCEPTED corrupted {meta['corrupt_olean']}!")
    refused.append(f"corrupted_olean:{meta['corrupt_olean']}")
    _clean_rmtree(bad_dir)
    _say(t0, f"lean/{pkg_name}: leanchecker -v --fresh Audit PASS + planted-false & corrupted-.olean refused")

    # 5. Semantic source mutants from lean_mutants.json
    muts_refused = 0
    if not skip_controls:
        t_m = time.monotonic()
        all_muts = json.loads((ROOT / "lean_mutants.json").read_text(encoding="utf-8"))["mutants"]
        pkg_muts = [m for m in all_muts if m["package"] == pkg_name]
        for m in pkg_muts:
            mdir = _writable_copy(pkg, work / f"mut_{m['id']}")
            target = mdir / m["file"]
            txt = target.read_text(encoding="utf-8")
            if m["kind"] == "replace":
                need(txt.count(m["old"]) == 1, f"mutant {m['id']} occurrence count != 1")
                new_txt = txt.replace(m["old"], m["new"])
            else:
                new_txt = va.apply_first_block_op(txt, m)
            need(new_txt != txt, f"mutant {m['id']} made no change")
            target.write_text(new_txt, encoding="utf-8")
            mp = subprocess.run(["lake", "build", m["module"]], cwd=mdir, env=env, capture_output=True, text=True)
            leaf = Path(m["file"]).stem
            ns_dir = Path(m["file"]).parent.name
            errs = re.findall(rf"error: (?:\S*/)?{re.escape(ns_dir)}/(\w+)\.lean:\d+:\d+", mp.stdout + mp.stderr)
            need(mp.returncode != 0 and errs and set(errs) == {leaf}, f"mutant {m['id']} ({m['name']}) not rejected cleanly in {leaf}.lean: rc={mp.returncode} errs={errs} {(mp.stdout + mp.stderr)[-400:]}")
            refused.append(m["id"])
            muts_refused += 1
            _clean_rmtree(mdir)
        secs["mutants"] = round(time.monotonic() - t_m, 2)
        _say(t0, f"lean/{pkg_name}: {muts_refused}/{len(pkg_muts)} localized semantic mutants refused in {secs['mutants']:.1f} s")

    return {
        "package": pkg_name,
        "root_module": root_mod,
        "theorems_audited": len(got),
        "leanchecker_fresh_audit": True,
        "mutants_refused": muts_refused,
        "controls_refused": len(refused),
        "seconds": secs,
    }


def main() -> int:
    _safe_set_nofile_limit()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", metavar="DIR", type=Path, help="directory containing recorded-replay-v1.0.0.tar")
    ap.add_argument("--with-lean", action="store_true", help="build and verify Lean 4.37.0 packages with leanchecker -v --fresh Audit and mutants")
    ap.add_argument("--pkg", metavar="NAME", action="append", help="Lean package(s) to verify: trim, probe, all (requires --with-lean)")
    ap.add_argument("--toolchain", metavar="DIR", help="Lean 4.37.0 dir or dir/bin (supports ~ expansion; requires --with-lean)")
    ap.add_argument("--skip-controls", action="store_true", help="skip semantic Lean mutants during --with-lean")
    ap.add_argument("--threads", type=int, default=1, help="LEAN_NUM_THREADS per Lean process (default %(default)s)")
    ap.add_argument("--out", metavar="FILE", type=Path, help="write JSON report to FILE")
    args = ap.parse_args()

    if (args.pkg or args.toolchain or args.skip_controls) and not args.with_lean:
        ap.error("--pkg, --toolchain, and --skip-controls require --with-lean")

    t0 = time.monotonic()
    try:
        # Upfront fail-closed validation BEFORE any slow work (< 0.5 s exit 2)
        out_path = _validate_out_path(args.out)
        chosen_pkgs = _resolve_pkgs(args.pkg) if args.with_lean else []
        asset_info = _validate_assets_upfront(args.assets)
        lean_tc = _validate_toolchain_upfront(args.toolchain, args.threads) if args.with_lean else None

        # Step 1: fast pure-stdlib integrity + hygiene + in-memory negative controls
        _say(t0, "running verify_all.py checks")
        va_summary = va.run_all(ROOT, verbose=True)

        report: dict[str, object] = {"verdict": "PASS", "verify_all": va_summary}
        work = Path(tempfile.mkdtemp(prefix="agent_trim_verify_"))
        try:
            if asset_info is not None:
                report["assets_replay"] = run_assets_replay(asset_info[0], work, t0)
            if lean_tc is not None:
                lean_env, lean_prefix, lean_ver = lean_tc
                _say(t0, f"Lean toolchain verified: {lean_ver} (prefix={lean_prefix})")
                lean_reports = {}
                for pkg_name in chosen_pkgs:
                    lean_reports[pkg_name] = _run_lean_pkg(pkg_name, work, lean_env, args.skip_controls, t0)
                report["lean_replay"] = {"version": lean_ver, "packages": lean_reports}
        finally:
            _clean_rmtree(work)

        report["wall_s"] = round(time.monotonic() - t0, 2)
        if out_path is not None:
            out_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        _say(t0, f"PASS verify.py complete in {report['wall_s']:.2f} s")
        return 0
    except Missing as exc:
        print(f"MISSING: {exc}", file=sys.stderr)
        return 2
    except Failed as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
