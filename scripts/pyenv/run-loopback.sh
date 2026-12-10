#!/bin/zsh
# Runs one script in the venv <name> (make-venv.sh) with loopback-only
# network (loopback.sb), so a client SDK reaches a local locus-server
# and nothing else; env -i and python -I as in run-offline.sh.
# Usage: run-loopback.sh <name> script.py [args...]
set -eu
D=${0:A:h}
name=${1:?usage: run-loopback.sh <name> script.py [args...]}
shift
py=${D:h:h}/.local-dev/pyenv/$name/venv/bin/python
[[ -x $py ]] || { print -u2 "no venv; run make-venv.sh $name"; exit 1; }
exec /usr/bin/env -i HOME=$HOME PATH=/usr/bin:/bin DO_NOT_TRACK=1 \
  /usr/bin/sandbox-exec -f $D/loopback.sb $py -I "$@"
