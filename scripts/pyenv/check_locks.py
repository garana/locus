#!/usr/bin/env python3
"""Checks the hash locks (scripts/pyenv/*.lock) against PyPI's advisory
data: for every name==version pin, PyPI's JSON API for that release
lists the known vulnerabilities (from the OSV database). No package
code is fetched or run; standard library only.

A lock may accept advisories it has reviewed, with a header line
`# accept: ID reason`, one per advisory, as pin_by_date.py writes them
from --accept. Accepted advisories are listed but do not fail the check.

Usage: python3 -I check_locks.py [lock ...]   (default: every lock here)
Exit status: 0 when no lock has an advisory it does not accept, else 1.
"""
import argparse
import json
import pathlib
import re
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^ \\]+)")
ACCEPT = re.compile(r"^# accept: (\S+)")


def advisories(name, ver):
    """@returns The release's known vulnerabilities, as PyPI lists them."""
    url = f"https://pypi.org/pypi/{name}/{ver}/json"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r).get("vulnerabilities") or []


def ids(v):
    """@returns Every id an advisory goes by (its own and its aliases)."""
    return {v["id"], *(v.get("aliases") or [])}


def check(lock):
    """@returns How many advisories of lock it does not accept."""
    lines = lock.read_text().splitlines()
    accepted = {m[1] for m in map(ACCEPT.match, lines) if m}
    bad = 0
    for m in filter(None, map(PIN.match, lines)):
        name, ver = m[1], m[2]
        for v in advisories(name, ver):
            ok = bool(ids(v) & accepted)
            bad += not ok
            fixed = ", ".join(v.get("fixed_in") or []) or "none listed"
            print(f"  {'accepted' if ok else 'OPEN    '} {name}=={ver}: "
                  f"{v['id']} (fixed in {fixed})")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("locks", nargs="*", type=pathlib.Path)
    a = ap.parse_args()
    total = 0
    for lock in a.locks or sorted(HERE.glob("*.lock")):
        print(f"{lock.name}:")
        n = check(lock)
        print(f"  {n} open" if n else "  no open advisory")
        total += n
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
