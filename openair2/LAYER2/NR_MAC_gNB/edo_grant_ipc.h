#ifndef EDO_GRANT_IPC_H
#define EDO_GRANT_IPC_H

#include <stdint.h>
#include <stdatomic.h>

/*
 * Real-time MAC grant communication.
 *
 * Producer: OAI gNB MAC scheduler.
 * Consumer: external GPU admission controller.
 *
 * Shared-memory transport, version 1.
 */

#define EDO_GRANT_IPC_NAME "/edo_mac_grants_v1"
#define EDO_GRANT_IPC_MAGIC 0x45444752u
#define EDO_GRANT_IPC_VERSION 1u

/* IPC-only metadata: the low bit of ndi is the real NDI (0 or 1); this
 * additional bit tags Msg3. No changes to the wire/shared-memory layout. */
#define EDO_GRANT_MSG3_NDI_FLAG 0x100

#define EDO_GRANT_IPC_CAPACITY 4096u

/* Information describing one completed UL grant. */
typedef struct {
  uint64_t grant_ready_ns;

  int32_t sched_frame;
  int32_t sched_slot;
  int32_t target_frame;
  int32_t target_slot;

  int32_t rnti;
  int32_t harq_pid;
  int32_t harq_round;
  int32_t rv;
  int32_t ndi;

  int32_t mcs;
  int32_t tbs_bytes;

  int32_t rb_start;
  int32_t rb_size;

  int32_t qm;
  int32_t target_code_rate;
  int32_t k2;

  int32_t start_symbol;
  int32_t n_symbols;
  int32_t n_layers;
  int32_t bg;

} edo_grant_event_t;

/*
 * Each slot has an atomic sequence number.
 *
 * The producer publishes a completed event by updating
 * the sequence number with release semantics.
 *
 * The consumer checks the sequence number using
 * acquire semantics before reading the event.
 *
 * The actual enqueue/dequeue protocol comes next.
 */
typedef struct {
  _Atomic uint64_t sequence;
  edo_grant_event_t event;
} edo_grant_ipc_slot_t;

/*
 * Shared-memory ring.
 *
 * write_pos: next position to reserve for publication.
 * read_pos:  next position to consume.
 * dropped:   number of events discarded when publication
 *            could not complete.
 *
 * ready remains zero until initialization is complete.
 */
typedef struct {
  _Atomic uint32_t ready;

  uint32_t magic;
  uint32_t version;
  uint32_t capacity;

  uint32_t producer_pid;
  uint32_t reserved;

  _Atomic uint64_t write_pos;
  _Atomic uint64_t read_pos;
  _Atomic uint64_t dropped;

  edo_grant_ipc_slot_t slots[EDO_GRANT_IPC_CAPACITY];

} edo_grant_ipc_shared_t;

/* Validate the event ABI on our target architecture. */
_Static_assert(sizeof(edo_grant_event_t) == 88,
               "Unexpected grant event size");

/*
 * Nonblocking multi-producer enqueue.
 *
 * Returns:
 *   1 = event published successfully
 *   0 = event dropped (queue full or contention)
 *
 * No memory allocation, locks, or system calls.
 */
static inline int edo_grant_ipc_try_push(
    edo_grant_ipc_shared_t *shm,
    const edo_grant_event_t *event)
{
    /*
     * Bounded retries: the MAC scheduler must never
     * wait indefinitely for another producer.
     */
    for (unsigned attempt = 0; attempt < 8; attempt++) {

        uint64_t pos = atomic_load_explicit(
            &shm->write_pos, memory_order_relaxed);

        edo_grant_ipc_slot_t *slot =
            &shm->slots[pos % EDO_GRANT_IPC_CAPACITY];

        uint64_t seq = atomic_load_explicit(
            &slot->sequence, memory_order_acquire);

        int64_t diff = (int64_t)(seq - pos);

        if (diff == 0) {

            if (atomic_compare_exchange_weak_explicit(
                    &shm->write_pos,
                    &pos,
                    pos + 1,
                    memory_order_relaxed,
                    memory_order_relaxed)) {

                /* We exclusively own this slot. */
                slot->event = *event;

                /* Publish the completed event. */
                atomic_store_explicit(
                    &slot->sequence,
                    pos + 1,
                    memory_order_release);

                return 1;
            }

        } else if (diff < 0) {

            /* Queue is full. */
            break;
        }
    }

    /* Record publication failures. */
    atomic_fetch_add_explicit(
        &shm->dropped, 1, memory_order_relaxed);

    return 0;
}


/*
 * Single-consumer dequeue.
 *
 * Returns:
 *   1 = event retrieved successfully
 *   0 = no completed event available
 */
static inline int edo_grant_ipc_try_pop(
    edo_grant_ipc_shared_t *shm,
    edo_grant_event_t *event)
{
    uint64_t pos = atomic_load_explicit(
        &shm->read_pos, memory_order_relaxed);

    edo_grant_ipc_slot_t *slot =
        &shm->slots[pos % EDO_GRANT_IPC_CAPACITY];

    uint64_t seq = atomic_load_explicit(
        &slot->sequence, memory_order_acquire);

    if (seq != pos + 1)
        return 0;

    /* Read the completed event. */
    *event = slot->event;

    /* Release the slot for reuse. */
    atomic_store_explicit(
        &slot->sequence,
        pos + EDO_GRANT_IPC_CAPACITY,
        memory_order_release);

    atomic_store_explicit(
        &shm->read_pos,
        pos + 1,
        memory_order_relaxed);

    return 1;
}

#endif /* EDO_GRANT_IPC_H */