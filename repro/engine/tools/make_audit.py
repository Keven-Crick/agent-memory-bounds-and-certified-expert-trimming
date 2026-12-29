#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Writes Audit.lean: one `#print axioms` for every theorem of the project, private ones excluded. With --check it compares instead.

  python3 make_audit.py FOLDER [--check]
"""
import re, sys
from pathlib import Path


def theorems(root):
    out, mods = [], []
    for p in sorted(q for q in root.glob('*/**/*.lean') if '.lake' not in q.parts):
        t = re.sub(r'/-.*?-/', lambda m: '\n' * m.group(0).count('\n'), p.read_text(encoding='utf-8'), flags=re.S); space = []; mods.append('.'.join(p.relative_to(root).with_suffix('').parts))
        for l in t.splitlines():
            if m := re.match(r'namespace (\S+)', l): space.append(m.group(1))
            elif m := re.match(r'end (\S+)', l):
                if space and space[-1] == m.group(1): space.pop()
            elif m := re.match(r'(?:@\[[^\]]*\] )?theorem (\S+)', l): out.append('.'.join([*space, m.group(1)]))
    assert len(out) == len(set(out)), [n for n in out if out.count(n) > 1]
    return mods, out


def main():
    root = Path(sys.argv[1]); mods, names = theorems(root)
    text = '-- Copyright (c) 2026 Keven Crick\n-- SPDX-License-Identifier: Apache-2.0\n-- Written by tools/make_audit.py: the axioms of all %d theorems.\n' % len(names) + ''.join('import %s\n' % m for m in mods) + '\n' + ''.join('#print axioms %s\n' % n for n in names); f = root / 'Audit.lean'
    if '--check' in sys.argv: ok = f.read_text(encoding='utf-8') == text; print(len(names), 'theorems, list', 'complete' if ok else 'DIFFERS'); return not ok
    f.write_text(text, encoding='utf-8'); print(len(names), 'theorems in', len(mods), 'modules'); return 0


if __name__ == '__main__': sys.exit(main())
