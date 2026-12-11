# Continuous profiling

Grafana Alloy samples the CPU stacks of locus processes by eBPF and
pushes them to a Pyroscope server; Grafana shows them as flame graphs.
Only processes named `locus-*` or `locus_*` are sampled. Tested with
Alloy 1.22.0 and Pyroscope 2.4.4 on Linux 6.8 (x86-64) and Linux 6.12
(arm64, the Raspberry Pi kernel).

- `locus.alloy`: the Alloy configuration.
- `alloy-locus.service`: a systemd unit that runs it as root.

## What a profile shows

- `service_name`: the program (`locus-run`, `locus-server`, ...), and a
  `host` label.
- C++ names as written (`demangle = "full"`).
- The thread as the root frame of each stack (`comm = "stackframe"`):
  `locus-pool<i>`, `locus-engine`, `locus-http`, ...; the main thread
  keeps the program's name.
- CPU time only: work running on a GPU does not appear here (see GPU
  time below).
- A process that ends within about 15 s may be missed: Alloy looks for
  new processes every 15 s.

## GPU time

A `locus-server` started with `LOCUS_GPU_PROFILE=1` measures its own
GPU work (CUDA and Vulkan) and serves it at `/debug/pprof/gpu`. The
`locus_gpu` block of `locus.alloy` pulls it every 15 s into the same
Pyroscope, as profile type `gpu` of service `locus-server`. Each stack
is device, phase (`prefill`, `decode`), kernel, with `idle` for the
time the device had no work; kernels that ran at once share that time,
so a window sums to its length. Set `LOCUS_SERVER_ADDR` in Alloy's
environment to the server's `host:port` (default `127.0.0.1:8080`).
A server with keys (`--auth-helper`) refuses a scrape without one
(401; Alloy logs "fetch profile failed"): uncomment `bearer_token_file`
in the block and put a key the server allows in that file, owned by
root, mode 0600.

Checked on the i5-2400 with a GTX 750 Ti: Qwen2.5 0.5B Q8_0 on CUDA,
a minute of completions, three scrapes: 45 s as decode 38.5 s, idle
5.0 s and prefill 1.5 s, then by kernel; and the same with keys on
and `bearer_token_file` set.

## Cost

Llama 3.2 1B Q4_K_M, a prompt of about 2100 tokens and 64 decoded
tokens, Alloy running against stopped, medians in tok/s:

| host                   | rounds | prefill on / off     | decode on / off |
|------------------------|--------|----------------------|-----------------|
| i5-2400, `sse4`        | 4      | 39.1 / 40.05 (-2.4%) | 9.85 / 9.4      |
| Raspberry Pi 5, `neon` | 5      | 57.7 / 58.8 (-1.9%)  | 7.1 / 7.1       |

Prefill is about 2% slower, decode no slower.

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
   `PYROSCOPE_URL` set to the server (and `LOCUS_SERVER_ADDR` for GPU
   time); then
   `systemctl enable --now alloy-locus`. Give the server by IP
   address: Alloy does not resolve mDNS names (`host.local`).
3. In Grafana, a `grafana-pyroscope-datasource` pointing at the
   server; a flame graph panel or Explore, then Profiles, shows them.

BTF (`/sys/kernel/btf/vmlinux`) is not needed: on the Raspberry Pi
kernel, which has none, the profiler logs that it uses binary analysis
and loads.

On a small host, cap Alloy's memory below the unit's 512M. Where the
kernel boots with the memory cgroup off (the Raspberry Pi's default,
`cgroup_disable=memory`), `MemoryMax` caps nothing: use
`Environment=GOMEMLIMIT=250MiB` and `OOMScoreAdjust=1000` instead, so
Alloy is the first process the kernel ends when memory runs out.
