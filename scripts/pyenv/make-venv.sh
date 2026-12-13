#!/bin/zsh
# Makes the venv <name> from scripts/pyenv/<name>.lock, in
# .local-dev/pyenv/<name>/venv, with CPython 3.12.13.
#
# pip runs with --isolated (no pip config or env vars read),
# --require-hashes (each wheel must match the lock's sha256) and
# --only-binary=:all: (wheels only, so no setup.py runs). The locks
# hold macOS arm64 wheels (pin_by_date.py).
#
# Usage: make-venv.sh <name>  (vl, lora, antigravity, piper, hidream)
# PYTHON overrides the interpreter (default: pyenv's 3.12.13).
set -eu
D=${0:A:h}
name=${1:?usage: make-venv.sh <name>}
lock=$D/$name.lock
[[ -f $lock ]] || { print -u2 "no lock: $lock"; exit 1; }
py=${PYTHON:-$HOME/.pyenv/versions/3.12.13/bin/python3}
ver=$($py -I -c 'import platform; print(platform.python_version())')
[[ $ver == 3.12.13 ]] || { print -u2 "$py is $ver, want 3.12.13"; exit 1; }
out=${D:h:h}/.local-dev/pyenv/$name
[[ -e $out/venv ]] && { print -u2 "$out/venv exists"; exit 1; }
mkdir -p $out
$py -I -m venv $out/venv
PIP_CONFIG_FILE=/dev/null $out/venv/bin/python -I -m pip install \
  --isolated --no-cache-dir --disable-pip-version-check \
  --require-hashes --only-binary=:all: -r $lock
print "made $out/venv from $lock"
