#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

#include "edo_grant_ipc.h"

#define N_PRODUCERS 4
#define EVENTS_PER_PRODUCER 20000

static edo_grant_ipc_shared_t ring;
static _Atomic uint64_t retries = 0;

static void initialize_ring(void)
{
    atomic_init(&ring.ready, 0);
    atomic_init(&ring.write_pos, 0);
    atomic_init(&ring.read_pos, 0);
    atomic_init(&ring.dropped, 0);

    ring.magic = EDO_GRANT_IPC_MAGIC;
    ring.version = EDO_GRANT_IPC_VERSION;
    ring.capacity = EDO_GRANT_IPC_CAPACITY;

    for (uint64_t i = 0; i < EDO_GRANT_IPC_CAPACITY; i++)
        atomic_init(&ring.slots[i].sequence, i);

    atomic_store_explicit(&ring.ready, 1, memory_order_release);
}

static void *producer(void *arg)
{
    const int id = *(int *)arg;

    for (uint64_t i = 0; i < EVENTS_PER_PRODUCER; i++) {
        edo_grant_event_t event = {0};

        event.grant_ready_ns = i;
        event.rnti = id;
        event.harq_pid = i % 16;

        while (!edo_grant_ipc_try_push(&ring, &event)) {
            atomic_fetch_add(&retries, 1);
            sched_yield();
        }
    }

    return NULL;
}

int main(void)
{
    initialize_ring();

    pthread_t threads[N_PRODUCERS];
    int ids[N_PRODUCERS];

    for (int i = 0; i < N_PRODUCERS; i++) {
        ids[i] = i;
        assert(pthread_create(&threads[i], NULL, producer, &ids[i]) == 0);
    }

    uint64_t last[N_PRODUCERS] = {0};
    uint64_t received_count = 0;

    const uint64_t expected =
        (uint64_t)N_PRODUCERS * EVENTS_PER_PRODUCER;

    while (received_count < expected) {
        edo_grant_event_t event;

        if (!edo_grant_ipc_try_pop(&ring, &event)) {
            sched_yield();
            continue;
        }

        assert(event.rnti >= 0 && event.rnti < N_PRODUCERS);

        const int id = event.rnti;

        /* Events from each individual producer must remain ordered. */
        assert(event.grant_ready_ns == last[id]);

        /* Verify that event fields remain consistent. */
        assert(event.harq_pid == (int32_t)(event.grant_ready_ns % 16));

        last[id]++;
        received_count++;
    }

    for (int i = 0; i < N_PRODUCERS; i++) {
        assert(pthread_join(threads[i], NULL) == 0);
        assert(last[i] == EVENTS_PER_PRODUCER);
    }

    printf("[PASS] Concurrent producer test\n");
    printf("  Producers: %d\n", N_PRODUCERS);
    printf("  Events received: %lu\n", (unsigned long)received_count);
    printf("  Publication retries: %lu\n",
           (unsigned long)atomic_load(&retries));
    printf("  Ring drops/rejections: %lu\n",
           (unsigned long)atomic_load(&ring.dropped));

    printf("\nAll concurrent tests passed!\n");

    return 0;
}