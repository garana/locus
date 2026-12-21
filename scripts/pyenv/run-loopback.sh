#!/bin/zsh
# Runs one script in the venv <name> (make-venv.sh) with loopback-only
# network, so a client SDK reaches a local locus-server and nothing
# else; env -i and python -I as in run-offline.sh.
# - macOS: sandbox-exec (loopback.sb) allows the host's 127.0.0.1 only,
#   so a server already running on the host is reachable.
# - Linux: a new user and network namespace (unshare -rn, or
#   $LOCUS_UNSHARE when set, as in run-offline.sh) whose own
#   loopback is brought up inside it; nothing else is reachable, not
#   even the host's 127.0.0.1, so the server must start inside it (as
#   the script's child, as make-rerank-golden.py starts llama-server).
# On a Linux host that does not allow unprivileged user namespaces it
# refuses to run rather than run with the network on.
# Usage: run-loopback.sh <name> script.py [args...]
set -eu
D=${0:A:h}
name=${1:?usage: run-loopback.sh <name> script.py [args...]}
shift
py=${D:h:h}/.local-dev/pyenv/$name/venv/bin/python
[[ -x $py ]] || { print -u2 "no venv; run make-venv.sh $name"; exit 1; }
envs=(HOME=$HOME PATH=/usr/bin:/bin DO_NOT_TRACK=1)
case $(uname -s) in
  Darwin)
    exec /usr/bin/env -i $envs \
      /usr/bin/sandbox-exec -f $D/loopback.sb $py -I "$@" ;;
  Linux)
    u=${LOCUS_UNSHARE:-unshare}
    # Check that the namespace can be made before trusting it.
    if ! $u -rn true 2>/dev/null; then
      print -u2 "run-loopback.sh: this host does not allow unprivileged"
      print -u2 "user namespaces ($u -rn fails), so the script would run"
      print -u2 "with the network on; refusing. On Ubuntu 24.04 the cause"
      print -u2 "is kernel.apparmor_restrict_unprivileged_userns = 1: run"
      print -u2 "ops/apparmor/locus-unshare.sh (a private unshare for your"
      print -u2 "group, needs root) and set LOCUS_UNSHARE as it prints."
      exit 1
    fi
    # ip by absolute path: /usr/sbin is outside env -i's PATH.
    [[ -x /usr/sbin/ip ]] || {
      print -u2 "run-loopback.sh: needs /usr/sbin/ip (iproute2) to bring"
      print -u2 "up the namespace's loopback"
      exit 1
    }
    exec /usr/bin/env -i $envs $u -rn /bin/sh -c \
      '/usr/sbin/ip link set lo up && exec "$0" -I "$@"' $py "$@" ;;
  *)
    print -u2 "run-loopback.sh: no network sandbox for $(uname -s)"
    exit 1 ;;
esac
