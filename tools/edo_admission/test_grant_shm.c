#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "edo_grant_ipc.h"

#define TEST_SHM "/edo_grant_test_v1"
#define N_EVENTS 1000u

static void initialize(edo_grant_ipc_shared_t *shm)
{
    atomic_init(&shm->ready, 0);
    shm->magic = EDO_GRANT_IPC_MAGIC;
    shm->version = EDO_GRANT_IPC_VERSION;
    shm->capacity = EDO_GRANT_IPC_CAPACITY;
    shm->producer_pid = (uint32_t)getpid();
    atomic_init(&shm->write_pos, 0);
    atomic_init(&shm->read_pos, 0);
    atomic_init(&shm->dropped, 0);
    for (uint64_t i = 0; i < EDO_GRANT_IPC_CAPACITY; i++)
        atomic_init(&shm->slots[i].sequence, i);
    atomic_store_explicit(&shm->ready, 1, memory_order_release);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s produce|consume|cleanup\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "cleanup") == 0) {
        if (shm_unlink(TEST_SHM) != 0 && errno != ENOENT) {
            perror("shm_unlink");
            return 1;
        }
        puts("Test shared memory removed");
        return 0;
    }
    const int producing = strcmp(argv[1], "produce") == 0;
    if (!producing && strcmp(argv[1], "consume") != 0)
        return 1;

    int flags = O_RDWR | (producing ? O_CREAT | O_EXCL : 0);
    int fd = shm_open(TEST_SHM, flags, 0600);
    if (fd < 0) { perror("shm_open"); return 1; }
    if (producing && ftruncate(fd, sizeof(edo_grant_ipc_shared_t)) != 0) {
        perror("ftruncate"); close(fd); return 1;
    }
    edo_grant_ipc_shared_t *shm = mmap(NULL, sizeof(*shm),
        PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (shm == MAP_FAILED) { perror("mmap"); return 1; }

    const struct timespec pause = { .tv_sec = 0, .tv_nsec = 500000L };
    if (producing) {
        initialize(shm);
        for (uint64_t i = 0; i < N_EVENTS; i++) {
            edo_grant_event_t event = {
                .grant_ready_ns = 1000000u + i,
                .rnti = 1234,
                .harq_pid = (int32_t)(i % 16u)
            };
            assert(edo_grant_ipc_try_push(shm, &event) == 1);
            nanosleep(&pause, NULL);
        }
        printf("[PRODUCER PASS] Published %u events\n", N_EVENTS);
    } else {
        if (atomic_load_explicit(&shm->ready, memory_order_acquire) != 1 ||
            shm->magic != EDO_GRANT_IPC_MAGIC ||
            shm->version != EDO_GRANT_IPC_VERSION ||
            shm->capacity != EDO_GRANT_IPC_CAPACITY) {
            fprintf(stderr, "Shared-memory header not ready or incompatible\n");
            munmap(shm, sizeof(*shm)); return 1;
        }
        for (uint64_t i = 0; i < N_EVENTS; i++) {
            edo_grant_event_t event;
            unsigned idle = 0;
            while (!edo_grant_ipc_try_pop(shm, &event)) {
                if (++idle == 20000) {
                    fprintf(stderr, "Timeout waiting for event %" PRIu64 "\n", i);
                    munmap(shm, sizeof(*shm)); return 1;
                }
                nanosleep(&pause, NULL);
            }
            assert(event.grant_ready_ns == 1000000u + i);
            assert(event.rnti == 1234);
            assert(event.harq_pid == (int32_t)(i % 16u));
        }
        printf("[CONSUMER PASS] Received %u events, drops=%" PRIu64 "\n",
            N_EVENTS, atomic_load(&shm->dropped));
    }
    munmap(shm, sizeof(*shm));
    return 0;
}
