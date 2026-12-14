#!/bin/zsh
# Runs one script in the venv <name> (make-venv.sh), offline:
# - the network is cut: on macOS sandbox-exec denies it (offline.sb); on
#   Linux the script runs in a new user and network namespace
#   (unshare -rn), which has no interface but a down loopback;
# - the Hugging Face libraries are told not to try (HF_HUB_OFFLINE...);
# - env -i starts from an empty environment;
# - python -I ignores PYTHON* variables, the user site and the script's
#   directory being first on sys.path.
# On a Linux host that does not allow unprivileged user namespaces it
# refuses to run rather than run with the network on.
# Usage: run-offline.sh <name> script.py [args...]
set -eu
D=${0:A:h}
name=${1:?usage: run-offline.sh <name> script.py [args...]}
shift
py=${D:h:h}/.local-dev/pyenv/$name/venv/bin/python
[[ -x $py ]] || { print -u2 "no venv; run make-venv.sh $name"; exit 1; }
envs=(HOME=$HOME PATH=/usr/bin:/bin
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
      HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1)
case $(uname -s) in
  Darwin)
    exec /usr/bin/env -i $envs \
      /usr/bin/sandbox-exec -f $D/offline.sb $py -I "$@" ;;
  Linux)
    # Check that the namespace can be made before trusting it.
    if ! unshare -rn true 2>/dev/null; then
      print -u2 "run-offline.sh: this host does not allow unprivileged user"
      print -u2 "namespaces (unshare -rn fails), so the script would run"
      print -u2 "with the network on; refusing. On Ubuntu 24.04 the cause is"
      print -u2 "kernel.apparmor_restrict_unprivileged_userns = 1: allow it"
      print -u2 "with an AppArmor profile for unshare that grants userns, or"
      print -u2 "set that sysctl to 0 (both need root, the owner's call)."
      exit 1
    fi
    exec /usr/bin/env -i $envs unshare -rn $py -I "$@" ;;
  *)
    print -u2 "run-offline.sh: no network sandbox for $(uname -s)"
    exit 1 ;;
esac
