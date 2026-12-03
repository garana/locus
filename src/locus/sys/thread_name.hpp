#pragma once

namespace locus::sys {

/**
 * Names the calling thread for profilers and debuggers (i#1381): perf,
 * an eBPF profiler, top -H and lldb show it. Linux keeps the first 15
 * characters; macOS names only the calling thread, so each thread names
 * itself as it starts. A failure is ignored (a name is a hint).
 * @param name A short role, e.g. "locus-pool3".
 */
void set_thread_name(const char* name);

}  // namespace locus::sys
