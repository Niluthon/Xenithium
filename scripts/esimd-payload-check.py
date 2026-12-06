#!/usr/bin/env python3
"""esimd-payload-check.py BINARY... [--limit 512] - the ESIMD kernels' argument payload, read from the AOT zeInfo.

Reads the zeInfo YAML text inside each AOT binary (strings-level, no YAML library) and reports every ESIMD kernel
(simd_size 1) whose cross-thread payload - the end of its last payload argument - exceeds the limit. Exit 1 if any does.

Why: on Arc Pro B70 (Xe2, NEO 26.44) an ESIMD kernel whose argument payload grew past 512 bytes (8 GRFs) read its
later arguments wrong - a by-value struct capture went from 448 to 528 bytes after two fields were added, and the
kernel's first pointer read from that struct faulted (GPU page faults at the heap base + the field offset) on all
four cards. Nothing warns at build time. SYCL (non-ESIMD) kernels use inline data and are not checked. Keep every
ESIMD payload at or below 512 bytes: capture the few scalars a kernel needs, not a whole struct.

    python3 scripts/esimd-payload-check.py build/xenithium-server
"""
import re
import subprocess
import sys


def kernels(path):
    out = subprocess.run(["strings", "-n", "4", path], capture_output=True, text=True, errors="ignore").stdout
    cur, in_pl, arg = None, False, None
    for ln in out.splitlines():
        m = re.match(r"^  - name:\s+(\S+)", ln)
        if m:
            if cur:
                yield cur
            cur, in_pl, arg = {"name": m.group(1), "simd": None, "end": 0}, False, None
            continue
        if cur is None:
            continue
        m = re.match(r"^      simd_size:\s+(\d+)", ln)
        if m and not in_pl:
            cur["simd"] = int(m.group(1))
            continue
        if re.match(r"^    payload_arguments:", ln):
            in_pl = True
            continue
        if re.match(r"^    [a-z_]+:", ln):
            in_pl, arg = False, None
            continue
        if in_pl:
            if re.match(r"^      - arg_type:", ln):
                arg = {}
                continue
            m = re.match(r"^        (offset|size):\s+(\d+)", ln)
            if m and arg is not None:
                arg[m.group(1)] = int(m.group(2))
                if "offset" in arg and "size" in arg:
                    cur["end"] = max(cur["end"], arg["offset"] + arg["size"])
    if cur:
        yield cur


def main(argv):
    limit, paths = 512, []
    it = iter(argv)
    for a in it:
        if a == "--limit":
            limit = int(next(it))
        else:
            paths.append(a)
    if not paths:
        print(__doc__)
        return 2
    bad = 0
    for p in paths:
        ks = {k["name"]: k for k in kernels(p) if k["simd"] == 1}
        if not ks:
            print(f"{p}: no ESIMD zeInfo found")
            bad += 1
            continue
        top = max(ks.values(), key=lambda k: k["end"])
        over = sorted((k for k in ks.values() if k["end"] > limit), key=lambda k: -k["end"])
        print(f"{p}: {len(ks)} ESIMD kernels, largest payload {top['end']} B ({top['name'][:90]}), over {limit} B: {len(over)}")
        for k in over:
            print(f"  OVER {k['end']} B {k['name']}")
        bad += len(over)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
