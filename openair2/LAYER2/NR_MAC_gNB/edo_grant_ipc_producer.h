#ifndef EDO_GRANT_IPC_PRODUCER_H
#define EDO_GRANT_IPC_PRODUCER_H

/*
 * Include this header from exactly one OAI translation unit:
 * gNB_scheduler_ulsch.c.
 *
 * POSIX shared-memory setup and teardown run outside the scheduler.
 * Publishing is a bounded, nonblocking operation in the scheduler.
 * Disabled unless EDO_GRANT_IPC_ENABLE=1 is present at process start.
 */
#include "edo_grant_ipc.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static edo_grant_ipc_shared_t *edo_grant_ipc_producer_shm = NULL;
static pid_t edo_grant_ipc_owner_pid = -1;

static void edo_grant_ipc_producer_stop(void)
{
  if (!edo_grant_ipc_producer_shm || getpid() != edo_grant_ipc_owner_pid)
    return;

  edo_grant_ipc_shared_t *shm = edo_grant_ipc_producer_shm;
  atomic_store_explicit(&shm->ready, 0, memory_order_release);
  uint64_t rejected = atomic_load_explicit(&shm->dropped, memory_order_relaxed);
  uint64_t reserved = atomic_load_explicit(&shm->write_pos, memory_order_relaxed);
  fprintf(stderr, "EDO IPC: shutting down; reserved=%" PRIu64
                  " rejected=%" PRIu64 "\n", reserved, rejected);
  munmap(shm, sizeof(*shm));
  edo_grant_ipc_producer_shm = NULL;
  if (shm_unlink(EDO_GRANT_IPC_NAME) != 0)
    fprintf(stderr, "EDO IPC: shm_unlink failed: %s\n", strerror(errno));
}

static void edo_grant_ipc_producer_start(void) __attribute__((constructor));

static void edo_grant_ipc_producer_start(void)
{
  const char *enabled = getenv("EDO_GRANT_IPC_ENABLE");
  if (!enabled || strcmp(enabled, "1") != 0)
    return;

  const int fd = shm_open(EDO_GRANT_IPC_NAME, O_RDWR | O_CREAT | O_EXCL, 0600);
  if (fd < 0) {
    fprintf(stderr, "EDO IPC: shm_open(%s) failed: %s; publisher disabled\n",
            EDO_GRANT_IPC_NAME, strerror(errno));
    return;
  }

  const size_t bytes = sizeof(edo_grant_ipc_shared_t);
  if (ftruncate(fd, (off_t)bytes) != 0) {
    fprintf(stderr, "EDO IPC: ftruncate failed: %s\n", strerror(errno));
    goto fail_fd;
  }

  edo_grant_ipc_shared_t *shm = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                                     MAP_SHARED, fd, 0);
  if (shm == MAP_FAILED) {
    fprintf(stderr, "EDO IPC: mmap failed: %s\n", strerror(errno));
    goto fail_fd;
  }
  close(fd);

  atomic_init(&shm->ready, 0);
  shm->magic = EDO_GRANT_IPC_MAGIC;
  shm->version = EDO_GRANT_IPC_VERSION;
  shm->capacity = EDO_GRANT_IPC_CAPACITY;
  shm->producer_pid = (uint32_t)getpid();
  shm->reserved = 0;
  atomic_init(&shm->write_pos, 0);
  atomic_init(&shm->read_pos, 0);
  atomic_init(&shm->dropped, 0);
  for (uint64_t i = 0; i < EDO_GRANT_IPC_CAPACITY; ++i)
    atomic_init(&shm->slots[i].sequence, i);

  if (!atomic_is_lock_free(&shm->write_pos) ||
      !atomic_is_lock_free(&shm->read_pos) ||
      !atomic_is_lock_free(&shm->slots[0].sequence)) {
    fprintf(stderr, "EDO IPC: atomics not lock-free; publisher disabled\n");
    munmap(shm, bytes);
    shm_unlink(EDO_GRANT_IPC_NAME);
    return;
  }

  edo_grant_ipc_owner_pid = getpid();
  edo_grant_ipc_producer_shm = shm;
  atexit(edo_grant_ipc_producer_stop);
  atomic_store_explicit(&shm->ready, 1, memory_order_release);
  fprintf(stderr, "EDO IPC: enabled pid=%ld shm=%s capacity=%u\n",
          (long)edo_grant_ipc_owner_pid, EDO_GRANT_IPC_NAME,
          (unsigned)EDO_GRANT_IPC_CAPACITY);
  return;

fail_fd:
  close(fd);
  shm_unlink(EDO_GRANT_IPC_NAME);
}

static inline void edo_grant_ipc_publish(const edo_grant_event_t *event)
{
  edo_grant_ipc_shared_t *shm = edo_grant_ipc_producer_shm;
  if (shm)
    (void)edo_grant_ipc_try_push(shm, event);
}

#endif /* EDO_GRANT_IPC_PRODUCER_H */
