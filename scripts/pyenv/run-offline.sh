#!/bin/zsh
# Runs one script in the venv <name> (make-venv.sh), offline:
# - sandbox-exec denies all network access (offline.sb);
# - the Hugging Face libraries are told not to try (HF_HUB_OFFLINE...);
# - env -i starts from an empty environment;
# - python -I ignores PYTHON* variables, the user site and the script's
#   directory being first on sys.path.
# Usage: run-offline.sh <name> script.py [args...]
set -eu
D=${0:A:h}
name=${1:?usage: run-offline.sh <name> script.py [args...]}
shift
py=${D:h:h}/.local-dev/pyenv/$name/venv/bin/python
[[ -x $py ]] || { print -u2 "no venv; run make-venv.sh $name"; exit 1; }
exec /usr/bin/env -i HOME=$HOME PATH=/usr/bin:/bin \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
  /usr/bin/sandbox-exec -f $D/offline.sb $py -I "$@"
