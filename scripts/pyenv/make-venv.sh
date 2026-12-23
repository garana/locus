#!/bin/zsh
# Makes the venv <name> from scripts/pyenv/<name>.lock, in
# .local-dev/pyenv/<name>/venv, with CPython 3.12 (any 3.12.x: the
# locks hold cp312 / abi3 / py3 wheels, which install on every patch).
#
# pip runs with --isolated (no pip config or env vars read),
# --require-hashes (each wheel must match the lock's sha256) and
# --only-binary=:all: (wheels only, so no setup.py runs). The locks
# hold macOS arm64 wheels, and the torch-free ones (snapback, piper,
# antigravity, convert) also manylinux x86_64 and aarch64 wheels
# (pin_by_date.py --linux); torch goldens are made on macOS. convert
# holds what the numpy-only GGUF converters need (numpy, gguf), at
# qwen21's versions, so a Linux host converts with the same bytes.
#
# Usage: make-venv.sh <name>  (vl, lora, antigravity, piper, hidream,
#   qwen2511, qwen21, snapback, janus, snac, convert)
# PYTHON overrides the interpreter (default: pyenv's 3.12.13; e.g.
# Homebrew's /opt/homebrew/bin/python3.12 where there is no pyenv).
set -eu
D=${0:A:h}
name=${1:?usage: make-venv.sh <name>}
lock=$D/$name.lock
[[ -f $lock ]] || { print -u2 "no lock: $lock"; exit 1; }
py=${PYTHON:-$HOME/.pyenv/versions/3.12.13/bin/python3}
ver=$($py -I -c 'import platform; print(platform.python_version())')
[[ $ver == 3.12.* ]] || { print -u2 "$py is $ver, want 3.12.x"; exit 1; }
out=${D:h:h}/.local-dev/pyenv/$name
[[ -e $out/venv ]] && { print -u2 "$out/venv exists"; exit 1; }
mkdir -p $out
$py -I -m venv $out/venv
PIP_CONFIG_FILE=/dev/null $out/venv/bin/python -I -m pip install \
  --isolated --no-cache-dir --disable-pip-version-check \
  --require-hashes --only-binary=:all: -r $lock
print "made $out/venv from $lock with CPython $ver ($py)"
