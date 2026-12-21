#!/bin/zsh
# Runs one script in the venv <name> (make-venv.sh), offline:
# - the network is cut: on macOS sandbox-exec denies it (offline.sb); on
#   Linux the script runs in a new user and network namespace
#   (unshare -rn, or $LOCUS_UNSHARE when set: a private copy that
#   ops/apparmor/locus-unshare.sh installs), which has no interface
#   but a down loopback;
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
    u=${LOCUS_UNSHARE:-unshare}
    # Check that the namespace can be made before trusting it.
    if ! $u -rn true 2>/dev/null; then
      print -u2 "run-offline.sh: this host does not allow unprivileged user"
      print -u2 "namespaces ($u -rn fails), so the script would run with"
      print -u2 "the network on; refusing. On Ubuntu 24.04 the cause is"
      print -u2 "kernel.apparmor_restrict_unprivileged_userns = 1: run"
      print -u2 "ops/apparmor/locus-unshare.sh (a private unshare for your"
      print -u2 "group, needs root) and set LOCUS_UNSHARE as it prints."
      exit 1
    fi
    exec /usr/bin/env -i $envs $u -rn $py -I "$@" ;;
  *)
    print -u2 "run-offline.sh: no network sandbox for $(uname -s)"
    exit 1 ;;
esac
