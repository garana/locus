#include "locus/sys/thread_name.hpp"

#include <pthread.h>

#include <cstring>

namespace locus::sys {

void set_thread_name(const char* name) {
    // Linux limits a name to 15 characters plus the terminator.
    char buf[16];
    std::strncpy(buf, name, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
#if defined(__APPLE__)
    pthread_setname_np(buf);
#elif defined(__linux__)
    pthread_setname_np(pthread_self(), buf);
#else
    (void)buf;
#endif
}

}  // namespace locus::sys
