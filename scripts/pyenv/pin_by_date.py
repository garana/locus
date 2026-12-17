#!/usr/bin/env python3
"""Writes a hash-locked requirements file, pinned by release date.

For each package it reads PyPI's JSON API (no package code is fetched
or run), takes the given exact version or else the newest release whose
files were all uploaded before --cutoff, and records the sha256 of every
wheel of that release that can install with CPython 3.12 on the chosen
platforms (cp312, abi3 or py3 tags): macOS arm64 (arm64, universal2 or
"any"), and with --linux also manylinux x86_64 and aarch64. Yanked
releases and pre-releases are skipped.

Two supply-chain rules (i#1540), for exact pins too:
- age: every file of a release must be at least MIN_AGE_DAYS old when
  the lock is made, and so must the cutoff, so a release pulled for
  malware in its first days never enters a lock;
- advisories: a release with a known vulnerability (PyPI's JSON API for
  that release, from the OSV database) is refused, unless each of its
  advisories is accepted with --accept ID=reason after review; the lock
  records accepted ones as `# accept: ID reason` lines, which
  check_locks.py honours when it re-checks the locks later.

List every package the venv needs, dependencies included: make-venv.sh
installs with --require-hashes, so pip fails on a missing one rather
than fetching it unpinned.

Usage: python3 -I pin_by_date.py --cutoff 2024-12-01 --out lora.lock \
           [--linux] [--accept GHSA-...=reason] \
           torch==2.5.1 diffusers==0.31.0 numpy filelock ...
"""
import argparse
import datetime as dt
import json
import re
import sys
import urllib.request

MIN_AGE_DAYS = 14

WHEEL = re.compile(r"^(?P<n>.+?)-(?P<v>[^-]+)(-\d[^-]*)?-(?P<py>[^-]+)-"
                   r"(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$")


def platforms(fn):
    """@returns The platforms wheel fn installs on with cp312, as a set
    of "any", "mac", "linux-x86_64" and "linux-aarch64"."""
    m = WHEEL.match(fn)
    if not m:
        return set()
    py = m["py"].split(".")
    abi = m["abi"].split(".")
    py_ok = any(p in ("cp312", "py3", "py2.py3") or p == "py312"
                for p in py) or "abi3" in abi and any(
                    p.startswith("cp3") for p in py)
    abi_ok = any(a in ("cp312", "abi3", "none") for a in abi)
    if not (py_ok and abi_ok):
        return set()
    out = set()
    for p in m["plat"].split("."):
        if p == "any":
            out.add("any")
        elif p.startswith("macosx") and ("arm64" in p or "universal2" in p):
            out.add("mac")
        elif p.startswith("manylinux") and p.endswith("_x86_64"):
            out.add("linux-x86_64")
        elif p.startswith("manylinux") and p.endswith("_aarch64"):
            out.add("linux-aarch64")
    return out


def is_pre(v):
    """@returns Whether version v looks like a pre- or dev release."""
    return re.search(r"(a|b|rc|dev|alpha|beta|pre)\d*", v) is not None


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def pick(name, want, cutoff, need):
    """@returns (version, upload date, [sha256]) for one package: its
    wheels for every platform in need (an "any" wheel covers all)."""
    data = fetch(f"https://pypi.org/pypi/{name}/json")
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
        wheels, got = [], set()
        for f in files:
            if f["packagetype"] != "bdist_wheel":
                continue
            p = platforms(f["filename"]) & (need | {"any"})
            if p:
                wheels.append(f)
                got |= p
        if not wheels or not ("any" in got or need <= got):
            continue
        if best is None or up > best[1]:
            best = (ver, up, [w["digests"]["sha256"] for w in wheels])
    if best is None:
        sys.exit(f"{name}: no cp312 wheels for {', '.join(sorted(need))} "
                 f"{'at ' + want if want else 'before the cutoff'}")
    return best


def open_advisories(name, ver, accepted):
    """@returns The release's known vulnerabilities not in accepted."""
    vulns = fetch(f"https://pypi.org/pypi/{name}/{ver}/json").get(
        "vulnerabilities") or []
    return [v for v in vulns
            if not ({v["id"], *(v.get("aliases") or [])} & accepted)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--linux", action="store_true",
                    help="also manylinux x86_64 and aarch64 wheels")
    ap.add_argument("--accept", action="append", default=[],
                    metavar="ID=REASON",
                    help="an advisory reviewed and accepted")
    ap.add_argument("pkgs", nargs="+", help="name or name==version")
    a = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    oldest = now - dt.timedelta(days=MIN_AGE_DAYS)
    cutoff = dt.datetime.fromisoformat(a.cutoff).replace(
        tzinfo=dt.timezone.utc)
    if cutoff > oldest:
        sys.exit(f"--cutoff {a.cutoff} is less than {MIN_AGE_DAYS} days "
                 f"ago; use {oldest.date()} or earlier")
    accepted = {}
    for spec in a.accept:
        aid, sep, why = spec.partition("=")
        if not sep or not why.strip():
            sys.exit(f"--accept {spec}: give ID=reason")
        accepted[aid] = why.strip()
    need = {"mac"} | ({"linux-x86_64", "linux-aarch64"} if a.linux else set())
    lines, failed = [], False
    for spec in sorted(a.pkgs, key=lambda s: norm(s.split("==")[0])):
        name, _, want = spec.partition("==")
        ver, up, hashes = pick(name, want or None, cutoff, need)
        print(f"{norm(name):24} {ver:12} uploaded {up.date()}"
              f"{'  (exact pin)' if want else ''}")
        if up > oldest:
            print(f"  REFUSED: uploaded less than {MIN_AGE_DAYS} days ago")
            failed = True
        for v in open_advisories(name, ver, set(accepted)):
            fixed = ", ".join(v.get("fixed_in") or []) or "none listed"
            print(f"  REFUSED: {v['id']} (fixed in {fixed})")
            failed = True
        lines.append(f"{norm(name)}=={ver} \\\n" + " \\\n".join(
            f"    --hash=sha256:{h}" for h in hashes))
    if failed:
        sys.exit(f"not written: pin versions at least {MIN_AGE_DAYS} days "
                 "old with no open advisory (the fixed_in ones), or "
                 "--accept reviewed advisories")
    plats = "macOS arm64" + (", manylinux x86_64 and aarch64"
                             if a.linux else "")
    with open(a.out, "w") as f:
        f.write(f"# Pinned by scripts' pin_by_date.py, cutoff {a.cutoff}, "
                f"{plats}; install with --require-hashes "
                "--only-binary=:all:.\n")
        for aid, why in sorted(accepted.items()):
            f.write(f"# accept: {aid} {why}\n")
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
