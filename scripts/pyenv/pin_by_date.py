#!/usr/bin/env python3
"""Writes a hash-locked requirements file, pinned by release date.

For each package it reads PyPI's JSON API (no package code is fetched
or run), takes the given exact version or else the newest release whose
files were all uploaded before --cutoff, and records the sha256 of every
wheel of that release that can install on macOS arm64 with CPython 3.12
(cp312 or py3 tags, arm64 or universal2 or "any" platforms). Yanked
releases and pre-releases are skipped.

List every package the venv needs, dependencies included: make-venv.sh
installs with --require-hashes, so pip fails on a missing one rather
than fetching it unpinned.

Usage: python3 -I pin_by_date.py --cutoff 2024-12-01 --out lora.lock \
           torch==2.5.1 diffusers==0.31.0 numpy filelock ...
"""
import argparse
import datetime as dt
import json
import re
import sys
import urllib.request

WHEEL = re.compile(r"^(?P<n>.+?)-(?P<v>[^-]+)(-\d[^-]*)?-(?P<py>[^-]+)-"
                   r"(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$")


def fits(fn):
    """@returns Whether wheel file name fn installs on cp312 arm64 macOS."""
    m = WHEEL.match(fn)
    if not m:
        return False
    py = m["py"].split(".")
    abi = m["abi"].split(".")
    plat = m["plat"].split(".")
    py_ok = any(p in ("cp312", "py3", "py2.py3") or p == "py312"
                for p in py) or "abi3" in abi and any(
                    p.startswith("cp3") for p in py)
    abi_ok = any(a in ("cp312", "abi3", "none") for a in abi)
    plat_ok = any(p == "any" or (p.startswith("macosx") and
                                 ("arm64" in p or "universal2" in p))
                  for p in plat)
    return py_ok and abi_ok and plat_ok


def is_pre(v):
    """@returns Whether version v looks like a pre- or dev release."""
    return re.search(r"(a|b|rc|dev|alpha|beta|pre)\d*", v) is not None


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def fetch(name):
    url = f"https://pypi.org/pypi/{name}/json"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def pick(name, want, cutoff):
    """@returns (version, upload date, [sha256]) for one package."""
    data = fetch(name)
    best = None
    for ver, files in data["releases"].items():
        if want is not None and ver != want:
            continue
        if want is None and is_pre(ver):
            continue
        if not files or any(f.get("yanked") for f in files):
            continue
        up = max(dt.datetime.fromisoformat(
            f["upload_time_iso_8601"].replace("Z", "+00:00"))
            for f in files)
        if want is None and up >= cutoff:
            continue
        wheels = [f for f in files
                  if f["packagetype"] == "bdist_wheel" and fits(f["filename"])]
        if not wheels:
            continue
        if best is None or up > best[1]:
            best = (ver, up, [w["digests"]["sha256"] for w in wheels])
    if best is None:
        sys.exit(f"{name}: no wheel for cp312 arm64 macOS "
                 f"{'at ' + want if want else 'before the cutoff'}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--out", required=True)
    ap.add_argument("pkgs", nargs="+", help="name or name==version")
    a = ap.parse_args()
    cutoff = dt.datetime.fromisoformat(a.cutoff).replace(
        tzinfo=dt.timezone.utc)
    lines = []
    for spec in sorted(a.pkgs, key=lambda s: norm(s.split("==")[0])):
        name, _, want = spec.partition("==")
        ver, up, hashes = pick(name, want or None, cutoff)
        print(f"{norm(name):24} {ver:12} uploaded {up.date()}"
              f"{'  (exact pin)' if want else ''}")
        lines.append(f"{norm(name)}=={ver} \\\n" + " \\\n".join(
            f"    --hash=sha256:{h}" for h in hashes))
    with open(a.out, "w") as f:
        f.write(f"# Pinned by scripts' pin_by_date.py, cutoff {a.cutoff};"
                " install with --require-hashes --only-binary=:all:.\n")
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
