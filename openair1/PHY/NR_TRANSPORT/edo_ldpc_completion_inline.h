#ifndef EDO_LDPC_COMPLETION_INLINE_H
#define EDO_LDPC_COMPLETION_INLINE_H

/*
 * Experimental OAI-side publisher for the v1 hybrid admission controller.
 * Self-contained (static inline), so no OAI CMake source-list changes are
 * necessary for this first instrumentation experiment.
 * ABI agrees with edo_controller_v1/src/edo_ldpc_completion.h.
 * NEVER call from an asynchronous CUDA launch before synchronization.
 */

#include <errno.h>
#include <stdint.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define EDO_LDPC_COMPLETION_INLINE_MAGIC UINT32_C(0x45444F43)
#define EDO_LDPC_COMPLETION_INLINE_VERSION UINT16_C(2)
#define EDO_LDPC_COMPLETION_INLINE_SOCKET "/tmp/edo_ldpc_completion_v1.sock"

typedef struct {
  uint32_t magic;
  uint16_t version;
  uint16_t size;
  uint64_t start_raw_ns;
  uint64_t end_raw_ns;
  uint16_t frame, slot, rnti;
  uint8_t harq_pid;
  uint8_t reserved;
} edo_ldpc_completion_inline_msg_t;

_Static_assert(sizeof(edo_ldpc_completion_inline_msg_t) == 32,
               "Unexpected completion message ABI");

static inline int edo_ldpc_completion_notify_inline(
    uint16_t frame, uint16_t slot, uint16_t rnti,
    uint8_t harq_pid, uint64_t start_raw_ns)
{
  /* A shared, nonblocking datagram socket. The first call creates it. */
  static _Atomic int cached_fd = ATOMIC_VAR_INIT(-1);
  int fd = atomic_load_explicit(&cached_fd, memory_order_acquire);
  if (fd < 0) {
    int made = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (made < 0) return -1;
    int expected = -1;
    if (!atomic_compare_exchange_strong_explicit(
            &cached_fd, &expected, made,
            memory_order_acq_rel, memory_order_acquire)) {
      close(made);
      fd = expected;
    } else {
      fd = made;
    }
  }

  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) return -1;
  uint64_t t_ns = (uint64_t)ts.tv_sec * UINT64_C(1000000000) +
                  (uint64_t)ts.tv_nsec;
  edo_ldpc_completion_inline_msg_t msg = {
    .magic = EDO_LDPC_COMPLETION_INLINE_MAGIC,
    .version = EDO_LDPC_COMPLETION_INLINE_VERSION,
    .size = sizeof(edo_ldpc_completion_inline_msg_t),
    .start_raw_ns = start_raw_ns,
    .end_raw_ns = t_ns,
    .frame = frame,
    .slot = slot,
    .rnti = rnti,
    .harq_pid = harq_pid,
  };
  struct sockaddr_un addr = {0};
  addr.sun_family = AF_UNIX;
  const char *path = EDO_LDPC_COMPLETION_INLINE_SOCKET;
  if (strlen(path) >= sizeof(addr.sun_path)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  strcpy(addr.sun_path, path);
  ssize_t n = sendto(fd, &msg, sizeof(msg), MSG_DONTWAIT,
                     (const struct sockaddr *)&addr, sizeof(addr));
  return n == (ssize_t)sizeof(msg) ? 0 : -1;
}

#endif /* EDO_LDPC_COMPLETION_INLINE_H */
