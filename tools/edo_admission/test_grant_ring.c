#include <assert.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

#include "edo_grant_ipc.h"

static edo_grant_ipc_shared_t ring;

static void initialize_ring(void)
{
    atomic_init(&ring.ready, 0);
    atomic_init(&ring.write_pos, 0);
    atomic_init(&ring.read_pos, 0);
    atomic_init(&ring.dropped, 0);

    ring.magic = EDO_GRANT_IPC_MAGIC;
    ring.version = EDO_GRANT_IPC_VERSION;
    ring.capacity = EDO_GRANT_IPC_CAPACITY;

    for (uint64_t i = 0; i < EDO_GRANT_IPC_CAPACITY; i++) {
        atomic_init(&ring.slots[i].sequence, i);
    }

    atomic_store_explicit(
        &ring.ready, 1, memory_order_release);
}

int main(void)
{
    initialize_ring();

    printf("Ring capacity: %u\n", EDO_GRANT_IPC_CAPACITY);
    printf("Event size: %zu bytes\n", sizeof(edo_grant_event_t));

    /* Verify atomic operations are lock-free on this platform. */
    assert(atomic_is_lock_free(&ring.write_pos));
    assert(atomic_is_lock_free(&ring.read_pos));
    assert(atomic_is_lock_free(&ring.slots[0].sequence));

    edo_grant_event_t event = {0};
    edo_grant_event_t received = {0};

    /* TEST 1: Fill the entire ring. */
    for (uint64_t i = 0; i < EDO_GRANT_IPC_CAPACITY; i++) {
        event.grant_ready_ns = i;
        event.rnti = 1234;

        assert(edo_grant_ipc_try_push(&ring, &event) == 1);
    }

    printf("[PASS] Ring filled successfully\n");

    /* TEST 2: Publishing to a full ring must fail. */
    assert(edo_grant_ipc_try_push(&ring, &event) == 0);
    assert(atomic_load(&ring.dropped) == 1);

    printf("[PASS] Overflow detected\n");

    /* TEST 3: Consume all events in FIFO order. */
    for (uint64_t i = 0; i < EDO_GRANT_IPC_CAPACITY; i++) {
        assert(edo_grant_ipc_try_pop(&ring, &received) == 1);
        assert(received.grant_ready_ns == i);
        assert(received.rnti == 1234);
    }

    assert(edo_grant_ipc_try_pop(&ring, &received) == 0);

    printf("[PASS] FIFO ordering verified\n");

    /* TEST 4: Reuse slots over multiple ring rotations. */
    for (uint64_t i = 0; i < 3 * EDO_GRANT_IPC_CAPACITY; i++) {
        event.grant_ready_ns = 1000000 + i;
        event.rnti = 5678;

        assert(edo_grant_ipc_try_push(&ring, &event) == 1);
        assert(edo_grant_ipc_try_pop(&ring, &received) == 1);

        assert(received.grant_ready_ns == event.grant_ready_ns);
        assert(received.rnti == event.rnti);
    }

    printf("[PASS] Ring wraparound verified\n");

    printf("\nFinal counters:\n");
    printf("  write_pos: %" PRIu64 "\n",
           atomic_load(&ring.write_pos));
    printf("  read_pos:  %" PRIu64 "\n",
           atomic_load(&ring.read_pos));
    printf("  dropped:   %" PRIu64 "\n",
           atomic_load(&ring.dropped));

    printf("\nAll tests passed!\n");

    return 0;
}