#!/bin/bash
# Lets one user's sandboxes run on a Linux host that blocks unprivileged
# user namespaces (Ubuntu 24.04: kernel.apparmor_restrict_unprivileged_userns
# = 1), without changing that block for anyone else.
#
# It installs a private copy of unshare that only the given group can run
# (root:<group>, mode 0750) and an AppArmor profile that grants user
# namespaces to that copy's path only. /usr/bin/unshare stays blocked.
# The profile is in /etc/apparmor.d, so it loads again at every boot.
#
# Run as the user who runs the sandboxes (it uses sudo):
#
#   ops/apparmor/locus-unshare.sh [group]     # default: your primary group
#
# Every member of that group can run the copy, and any program they run
# can use it to make user namespaces, not only the sandboxes. If your
# primary group is shared (e.g. "users"), pass a group that has only you
# in it. The profile needs AppArmor 4 (Ubuntu 24.04 has it); hosts with
# an older AppArmor do not block user namespaces and need no profile.
#
# Then point the sandbox runners at the copy, e.g. in your shell profile:
#
#   export LOCUS_UNSHARE=/usr/local/lib/locus/unshare
#
# scripts/pyenv/run-offline.sh and run-loopback.sh use $LOCUS_UNSHARE when
# it is set, and unshare from PATH otherwise.
#
# The copy does not get the distribution's security updates for unshare
# (util-linux). Run this script again after such an update.
#
# To remove:
#   sudo rm /etc/apparmor.d/locus-unshare
#   sudo apparmor_parser -R locus-unshare   # or reboot
#   sudo rm -r /usr/local/lib/locus
set -euo pipefail

group=${1:-$(id -gn)}
dir=/usr/local/lib/locus
copy=$dir/unshare
profile=/etc/apparmor.d/locus-unshare

[[ $(uname -s) == Linux ]] || { echo "Linux only" >&2; exit 1; }
getent group "$group" >/dev/null || {
  echo "no group $group" >&2; exit 1; }
src=$(command -v unshare) || { echo "no unshare on PATH" >&2; exit 1; }
command -v apparmor_parser >/dev/null || {
  echo "no apparmor_parser: AppArmor is not installed" >&2; exit 1; }

sudo install -d -m 0755 "$dir"
sudo install -o root -g "$group" -m 0750 "$src" "$copy"
sudo tee "$profile" >/dev/null <<EOF
abi <abi/4.0>,
include <tunables/global>

profile locus-unshare $copy flags=(unconfined) {
  userns,
  include if exists <local/locus-unshare>
}
EOF
sudo apparmor_parser -r "$profile"

if "$copy" -rn true; then
  echo "ok: $copy makes user and network namespaces"
else
  echo "FAILED: $copy cannot make a user namespace" >&2
  exit 1
fi
if unshare -rn true 2>/dev/null; then
  echo "note: $src also makes namespaces here (no host-wide block)"
else
  echo "ok: $src is still blocked for everyone else"
fi
echo "now: export LOCUS_UNSHARE=$copy"
