# Continuous profiling

Grafana Alloy samples the CPU stacks of locus processes by eBPF and
pushes them to a Pyroscope server; Grafana shows them as flame graphs.
Only processes named `locus-*` or `locus_*` are sampled. Tested with
Alloy 1.22.0 and Pyroscope 2.4.4 on Linux 6.8 (x86-64).

- `locus.alloy`: the Alloy configuration.
- `alloy-locus.service`: a systemd unit that runs it as root.

## What a profile shows

- `service_name`: the program (`locus-run`, `locus-server`, ...), and a
  `host` label.
- C++ names as written (`demangle = "full"`).
- The thread as the root frame of each stack (`comm = "stackframe"`):
  `locus-pool<i>`, `locus-engine`, `locus-http`, ...; the main thread
  keeps the program's name.
- CPU time only: work running on a GPU does not appear.
- A process that ends within about 15 s may be missed: Alloy looks for
  new processes every 15 s.

## Cost

Llama 3.2 1B Q4_K_M on an i5-2400 (`--backend sse4`), a 2058-token
prompt and 64 decoded tokens, Alloy on and stopped, 4 rounds: prefill
median 39.1 tok/s against 40.05 (about 2.4% slower), decode no slower.

## Setup

Use pinned releases from GitHub and check each download against the
release's checksums file.

1. A Pyroscope server, once for all hosts: the single binary, for
   example
   `pyroscope -architecture.storage=v2 -retention-period=7d`,
   with its working directory on a data disk. To keep its internal
   ports on loopback, add `-server.grpc-listen-address=127.0.0.1`,
   `-memberlist.bind-addr=127.0.0.1` and
   `-segment-writer.lifecycler.addr=127.0.0.1`: without the last one
   the segment writer advertises the host's LAN address, which
   nothing listens on, and every push is rejected. Only port 4040
   needs to be reachable by the other hosts.
2. Alloy on each host: the binary as `/usr/local/bin/alloy` and
   `locus.alloy` as `/etc/alloy-locus/locus.alloy`, owned by root;
   the unit as `/etc/systemd/system/alloy-locus.service` with
   `PYROSCOPE_URL` set to the server; then
   `systemctl enable --now alloy-locus`.
3. In Grafana, a `grafana-pyroscope-datasource` pointing at the
   server; a flame graph panel or Explore, then Profiles, shows them.

The tested host's kernel has BTF (`/sys/kernel/btf/vmlinux`); whether
Alloy's eBPF profiler runs on a kernel without it (the Raspberry Pi
kernel) is not tested yet.
