/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 */

/*! \file PHY/NR_TRANSPORT/nr_ulsch_decoding_slot.c
 * \brief Top-level routines for decoding  LDPC (ULSCH) transport channels from 38.212, V15.4.0 2018-12
 */

// [from gNB coding]
#include "edo_ldpc_completion_inline.h"
#include "PHY/defs_gNB.h"
#include "PHY/CODING/coding_extern.h"
#include "PHY/CODING/coding_defs.h"
#include "PHY/CODING/lte_interleaver_inline.h"
#include "PHY/CODING/nrLDPC_coding/nrLDPC_coding_interface.h"
#include "PHY/CODING/nrLDPC_extern.h"
#include "PHY/NR_TRANSPORT/nr_transport_common_proto.h"
#include "PHY/NR_TRANSPORT/nr_transport_proto.h"
#include "PHY/NR_TRANSPORT/nr_ulsch.h"
#include "PHY/NR_TRANSPORT/nr_dlsch.h"
#include "SCHED_NR/sched_nr.h"
#include "defs.h"
#include "bits.h"
#include "common/utils/LOG/log.h"
#include <syscall.h>
#include <time.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
// #define DEBUG_ULSCH_DECODING
// #define gNB_DEBUG_TRACE

#define OAI_UL_LDPC_MAX_NUM_LLR 27000 // 26112 // NR_LDPC_NCOL_BG1*NR_LDPC_ZMAX = 68*384
// #define DEBUG_CRC
#ifdef DEBUG_CRC
#define PRINT_CRC_CHECK(a) a
#else
#define PRINT_CRC_CHECK(a)
#endif

#ifdef LDPC_CUDA
#include <cuda_runtime.h>
#endif


// STRUCT PER LA PROFILAZIONE DELLE CHIAMATE LDPC DECODER
#define LDPC_TRACE_MAX 300000

typedef struct {
  uint64_t call_start_ns;
  uint64_t decoder_start_ns;
  uint64_t decoder_end_ns;
  uint64_t call_end_ns;

  uint64_t call_id;

  uint32_t frame;
  uint32_t A;
  uint32_t G;

  uint16_t slot;
  uint16_t nb_pusch;
  uint16_t pusch_id;
  uint16_t ulsch_id;
  uint16_t rnti;


  uint16_t C;
  uint16_t K;
  uint16_t Zc;
  uint16_t F;
  uint16_t nb_rb;

  uint16_t target_code_rate;

  uint8_t mcs;
  uint8_t Qm;
  uint8_t BG;
  uint8_t R;
  uint8_t max_ldpc_iterations;

  uint8_t harq_pid;
  uint8_t harq_round;
  uint8_t rv;
  uint8_t success;

  int32_t decoder_ret;
} ldpc_trace_entry_t;


static ldpc_trace_entry_t ldpc_trace[LDPC_TRACE_MAX];

static _Atomic uint32_t ldpc_trace_count = 0;
static _Atomic uint64_t ldpc_call_count = 0;


static inline uint64_t ldpc_trace_now_ns(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);

  return ((uint64_t)ts.tv_sec * 1000000000ULL)
       + (uint64_t)ts.tv_nsec;
}

static void ldpc_trace_dump(void)
{
  const char *path = getenv("LDPC_TRACE_FILE");

  if (!path)
    path = "/tmp/ldpc_trace.csv";

  FILE *f = fopen(path, "w");

  if (!f)
    return;

  fprintf(f,
          "call_id,"
          "call_start_ns,decoder_start_ns,decoder_end_ns,call_end_ns,"
          "frame,slot,nb_pusch,pusch_id,ulsch_id,rnti,"
          "A,G,MCS,NPRB,Qm,BG,C,K,Zc,F,"
          "target_code_rate,R,max_ldpc_iterations,"
          "harq_pid,harq_round,rv,success,decoder_ret\n");

  uint32_t total_seen = atomic_load(&ldpc_trace_count);

  uint32_t count = total_seen;
  if (count > LDPC_TRACE_MAX)
    count = LDPC_TRACE_MAX;

  for (uint32_t i = 0; i < count; i++) {
    ldpc_trace_entry_t *e = &ldpc_trace[i];

    fprintf(f,
            "%lu,%lu,%lu,%lu,%lu,"
            "%u,%u,%u,%u,%u,%u,"
            "%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,"
            "%u,%u,%u,"
            "%u,%u,%u,%u,%d\n",
            e->call_id,
            e->call_start_ns,
            e->decoder_start_ns,
            e->decoder_end_ns,
            e->call_end_ns,
            e->frame,
            e->slot,
            e->nb_pusch,
            e->pusch_id,
            e->ulsch_id,
            e->rnti,
            e->A,
            e->G,
            e->mcs,
            e->nb_rb,
            e->Qm,
            e->BG,
            e->C,
            e->K,
            e->Zc,
            e->F,
            e->target_code_rate,
            e->R,
            e->max_ldpc_iterations,
            e->harq_pid,
            e->harq_round,
            e->rv,
            e->success,
            e->decoder_ret);
  }

  fclose(f);

  fprintf(stderr,
        "\nLDPC trace: wrote %u entries to %s (%u observed, %u dropped)\n",
        count,
        path,
        total_seen,
        total_seen > count ? total_seen - count : 0);
}

uint16_t nr_ulsch_max_num_segments(uint16_t N_RB_UL)
{
  uint16_t a_segments = MAX_NUM_NR_ULSCH_SEGMENTS; // number of segments to be allocated

  if (N_RB_UL != 273) {
    a_segments = a_segments * N_RB_UL;
    a_segments = a_segments / 273 + 1;
  }
  return a_segments;
}

void free_gNB_ulsch(NR_gNB_ULSCH_t *ulsch, uint16_t N_RB_UL)
{
  if (ulsch->harq_process) {
    if (ulsch->harq_process->b) {
      free_and_zero(ulsch->harq_process->b);
      ulsch->harq_process->b = NULL;
    }
#ifdef LDPC_CUDA
    // allocated with cudaHostAlloc() in new_gNB_ulsch(); decoding completes synchronously, so no GPU
    // work references them once the L1 threads are stopped
    cudaFreeHost(ulsch->harq_process->c);
    ulsch->harq_process->c = NULL;
    cudaFreeHost(ulsch->harq_process->d);
    ulsch->harq_process->d = NULL;
#else
    free_and_zero(ulsch->harq_process->c);
    free_and_zero(ulsch->harq_process->d);
#endif
    free_and_zero(ulsch->harq_process);
    ulsch->harq_process = NULL;
  }
}

NR_gNB_ULSCH_t new_gNB_ulsch(uint8_t max_ldpc_iterations, uint16_t N_RB_UL)
{ 
  // START for ldpc time profile (edo)
  static atomic_bool trace_dump_registered = false;

  bool expected = false;

  if (atomic_compare_exchange_strong(&trace_dump_registered,
                                    &expected,
                                    true)) {
    atexit(ldpc_trace_dump);
  }
  // END for ldpc time profile (edo)
  const uint16_t a_segments = nr_ulsch_max_num_segments(N_RB_UL); // number of segments to be allocated

  uint32_t ulsch_bytes = a_segments * 1056; // allocated bytes per segment
  NR_gNB_ULSCH_t ulsch = {0};

  ulsch.max_ldpc_iterations = max_ldpc_iterations;
  ulsch.harq_pid = -1;
  ulsch.active = false;

  NR_UL_gNB_HARQ_t *harq = malloc16_clear(sizeof(*harq));
  init_abort(&harq->abort_decode);
  ulsch.harq_process = harq;
  harq->b = malloc16_clear(ulsch_bytes * sizeof(*harq->b));
  // Allocate one contiguous buffer fr all c/d arrays to simplify addressing for GPU LDPC offload
#ifdef LDPC_CUDA
  cudaError_t err = cudaHostAlloc((void **)&harq->c, a_segments * 8448 * sizeof(*harq->c), cudaHostAllocMapped);
  AssertFatal(err == cudaSuccess, "CUDA cudaHostAlloc failed for harq->c: %s\n", cudaGetErrorString(err));

  err = cudaHostAlloc((void **)&harq->d, a_segments * 64 * 384 * sizeof(*harq->d), cudaHostAllocMapped);
  AssertFatal(err == cudaSuccess, "CUDA cudaHostAlloc failed for harq->d: %s\n", cudaGetErrorString(err));
#else
  harq->c = malloc16_clear(a_segments * 8448 * sizeof(*harq->c));
  harq->d = malloc16_clear(a_segments * 68 * 384 * sizeof(*harq->d));
#endif
  return (ulsch);
}

int nr_ulsch_decoding(PHY_VARS_gNB *phy_vars_gNB,
                      NR_DL_FRAME_PARMS *frame_parms,
                      uint32_t frame,
                      uint8_t nr_tti_rx,
                      int *ULSCH_ids,
                      int nb_pusch)
{
  // START for ldpc time profile (edo)
  uint64_t trace_call_start_ns = ldpc_trace_now_ns();

  uint64_t trace_call_id =
      atomic_fetch_add(&ldpc_call_count, 1);

  uint32_t trace_indices[nb_pusch];

  for (int i = 0; i < nb_pusch; i++)
    trace_indices[i] = UINT32_MAX;
  // END for ldpc time profile (edo)  
  nrLDPC_TB_decoding_parameters_t TBs[nb_pusch];
  memset(TBs, 0, sizeof(TBs));
  nrLDPC_slot_decoding_parameters_t slot_parameters = {.frame = frame,
                                                       .slot = nr_tti_rx,
                                                       .nb_TBs = nb_pusch,
                                                       .threadPool = &phy_vars_gNB->threadPool,
                                                       .TBs = TBs};

  int max_num_segments = 0;

  for (uint8_t pusch_id = 0; pusch_id < nb_pusch; pusch_id++) {
    uint8_t ULSCH_id = ULSCH_ids[pusch_id];
    NR_gNB_ULSCH_t *ulsch = &phy_vars_gNB->ulsch[ULSCH_id];
    NR_gNB_PUSCH *pusch = &phy_vars_gNB->pusch_vars[ULSCH_id];
    NR_UL_gNB_HARQ_t *harq_process = ulsch->harq_process;
    const nfapi_nr_pusch_pdu_t *pusch_pdu = &harq_process->ulsch_pdu;
    uint8_t harq_pid = ulsch->harq_pid;

    nrLDPC_TB_decoding_parameters_t *TB_parameters = &TBs[pusch_id];

    if (!harq_process) {
      LOG_E(PHY, "ulsch_decoding.c: NULL harq_process pointer\n");
      return -1;
    }

    uint8_t number_dmrs_symbols = count_bits64_with_mask(pusch_pdu->ul_dmrs_symb_pos, pusch_pdu->start_symbol_index, pusch_pdu->nr_of_symbols);
    int factor = pusch_pdu->dmrs_config_type == pusch_dmrs_type1 ? 6 : 4;
    int nb_re_dmrs = factor * pusch_pdu->num_dmrs_cdm_grps_no_data;
    uint32_t G = nr_get_G(pusch_pdu->rb_size,
                          pusch_pdu->nr_of_symbols,
                          nb_re_dmrs,
                          number_dmrs_symbols, // number of dmrs symbols irrespective of single or double symbol dmrs
                          ulsch->unav_res,
                          pusch_pdu->qam_mod_order,
                          pusch_pdu->nrOfLayers);
    DevAssert(G > 0);
    TB_parameters->G = G;


    // The harq_pid is not unique among the active HARQ processes in the instance so we use ULSCH_id instead.
    // A ULSCH context is bound to exactly one (RNTI, harq_pid) while it is active (find_nr_ulsch_idx()),
    // a retransmission finds the same context, and the context is released only after a successful
    // decode (or after NUMBER_FRAMES_PHY_UE_INACTIVE frames without activity). ULSCH_id therefore
    // identifies the HARQ process for its whole lifetime, like the per-context harq_process->d buffer
    // used by the CPU decoder. The coding library is initialised with max_nb_pusch ids (nr_init.c).
    AssertFatal(ULSCH_id < phy_vars_gNB->max_nb_pusch,
                "ULSCH_id %d out of range (max_nb_pusch %d), harq_pid %d\n",
                ULSCH_id,
                phy_vars_gNB->max_nb_pusch,
                harq_pid);
    TB_parameters->harq_unique_pid = ULSCH_id;

    // ------------------------------------------------------------------
    TB_parameters->nb_rb = pusch_pdu->rb_size;
    TB_parameters->Qm = pusch_pdu->qam_mod_order;
    TB_parameters->mcs = pusch_pdu->mcs_index;
    TB_parameters->nb_layers = pusch_pdu->nrOfLayers;
    // ------------------------------------------------------------------

    TB_parameters->processedSegments = &harq_process->processedSegments;

    TB_parameters->BG = pusch_pdu->maintenance_parms_v3.ldpcBaseGraph;
    TB_parameters->A = pusch_pdu->pusch_data.tb_size << 3;
    NR_gNB_PHY_STATS_t *stats = get_phy_stats(phy_vars_gNB, ulsch->rnti);
    if (stats) {
      stats->frame = frame;
      stats->ulsch_stats.round_trials[harq_process->round]++;
      const uint8_t num_streams = pusch_pdu->param_v4.numSpatialStreamIndices;
      for (int aarx = 0; aarx < num_streams; aarx++) {
        stats->ulsch_stats.power[aarx] = dB_fixed_x10(pusch->ulsch_power[aarx]);
        stats->ulsch_stats.noise_power[aarx] = dB_fixed_x10(pusch->ulsch_noise_power[aarx]);
      }
      if (!harq_process->harq_to_be_cleared) {
        stats->ulsch_stats.current_Qm = TB_parameters->Qm;
        stats->ulsch_stats.current_RI = TB_parameters->nb_layers;
        stats->ulsch_stats.total_bytes_tx += pusch_pdu->pusch_data.tb_size;
      }
    }

    LOG_D(PHY,
          "ULSCH Decoding, harq_pid %d rnti %x TBS %d G %d mcs %d Nl %d nb_rb %d, Qm %d, Coderate %f RV %d round %d new RX %d\n",
          harq_pid,
          ulsch->rnti,
          TB_parameters->A,
          TB_parameters->G,
          TB_parameters->mcs,
          TB_parameters->nb_layers,
          TB_parameters->nb_rb,
          TB_parameters->Qm,
          pusch_pdu->target_code_rate / 10240.0f,
          pusch_pdu->pusch_data.rv_index,
          harq_process->round,
          harq_process->harq_to_be_cleared);

    // [hna] Perform nr_segmenation with input and output set to NULL to calculate only (C, K, Z, F)
    nr_segmentation(NULL,
                    NULL,
                    lenWithCrc(1, TB_parameters->A), // size in case of 1 segment
                    &TB_parameters->C,
                    &TB_parameters->K,
                    &TB_parameters->Z, // [hna] Z is Zc
                    &TB_parameters->F,
                    TB_parameters->BG);
    harq_process->C = TB_parameters->C;
    harq_process->K = TB_parameters->K;
    harq_process->Z = TB_parameters->Z;
    harq_process->F = TB_parameters->F;

    uint16_t a_segments = MAX_NUM_NR_ULSCH_SEGMENTS_PER_LAYER * TB_parameters->nb_layers; // number of segments to be allocated
    if (TB_parameters->C > a_segments) {
      LOG_E(PHY, "nr_segmentation.c: too many segments %d, A %d\n", harq_process->C, TB_parameters->A);
      return (-1);
    }
    if (TB_parameters->nb_rb != 273) {
      a_segments = a_segments * TB_parameters->nb_rb;
      a_segments = a_segments / 273 + 1;
    }
    if (TB_parameters->C > a_segments) {
      LOG_E(PHY, "Illegal harq_process->C %d > %d\n", harq_process->C, a_segments);
      return -1;
    }
    max_num_segments = max(max_num_segments, TB_parameters->C);

#ifdef DEBUG_ULSCH_DECODING
    printf("ulsch decoding nr segmentation Z %d\n", TB_parameters->Z);
    if (!frame % 100)
      printf("K %d C %d Z %d \n", TB_parameters->K, TB_parameters->C, TB_parameters->Z);
    printf("Segmentation: C %d, K %d\n", TB_parameters->C, TB_parameters->K);
#endif

    TB_parameters->max_ldpc_iterations = ulsch->max_ldpc_iterations;
    TB_parameters->rv_index = pusch_pdu->pusch_data.rv_index;
    TB_parameters->tbslbrm = pusch_pdu->maintenance_parms_v3.tbSizeLbrmBytes;
    TB_parameters->abort_decode = &harq_process->abort_decode;
    set_abort(&harq_process->abort_decode, false);
  }

  for (uint8_t pusch_id = 0; pusch_id < nb_pusch; pusch_id++) {
    uint8_t ULSCH_id = ULSCH_ids[pusch_id];
    NR_gNB_ULSCH_t *ulsch = &phy_vars_gNB->ulsch[ULSCH_id];
    NR_UL_gNB_HARQ_t *harq_process = ulsch->harq_process;
#ifdef LDPC_CUDA
    int16_t *ulsch_llr = phy_vars_gNB->pusch_vars[ULSCH_id].llr_dev;
#else
    int16_t *ulsch_llr = phy_vars_gNB->pusch_vars[ULSCH_id].llr;
#endif

    if (!ulsch_llr) {
      LOG_E(PHY, "ulsch_decoding.c: NULL ulsch_llr pointer\n");
      return -1;
    }

    nrLDPC_TB_decoding_parameters_t *TB_parameters = &TBs[pusch_id];
    int E = nr_get_E(TB_parameters->G, TB_parameters->C, TB_parameters->Qm, TB_parameters->nb_layers, 0);
    if (E < 0)
      return -1;
    TB_parameters->llr = ulsch_llr;
    TB_parameters->d = harq_process->d;
    TB_parameters->c = harq_process->c;
    TB_parameters->E = E;
    TB_parameters->first_rE2 = TB_parameters->C;
    TB_parameters->E2 = TB_parameters->E;
    TB_parameters->R = nr_get_R_ldpc_decoder(TB_parameters->rv_index,
                                             TB_parameters->E,
                                             TB_parameters->BG,
                                             TB_parameters->Z,
                                             &harq_process->llrLen,
                                             harq_process->round);
    for (int r = 0; r < TB_parameters->C; r++)
      TB_parameters->decodeSuccess[r] = false;
    TB_parameters->d_to_be_cleared = harq_process->harq_to_be_cleared;
    reset_meas(&TB_parameters->ts_deinterleave);
    reset_meas(&TB_parameters->ts_rate_unmatch);
    reset_meas(&TB_parameters->ts_seg_prep);
    reset_meas(&TB_parameters->ts_ldpc_decode);
    for (int r = 0; r < TB_parameters->C; r++) {
      int Etmp = nr_get_E(TB_parameters->G, TB_parameters->C, TB_parameters->Qm, TB_parameters->nb_layers, r);
      if (TB_parameters->E != Etmp) {
        TB_parameters->E2 = Etmp;
        TB_parameters->R2 = nr_get_R_ldpc_decoder(TB_parameters->rv_index,
                                                  TB_parameters->E2,
                                                  TB_parameters->BG,
                                                  TB_parameters->Z,
                                                  &harq_process->llrLen,
                                                  harq_process->round);
        TB_parameters->first_rE2 = r;
        break;
      }
    }
    /* ---------- START EDO LDPC TRACE: one entry for this TB ---------- */

    uint32_t trace_idx =
    atomic_fetch_add(&ldpc_trace_count, 1);

    if (trace_idx < LDPC_TRACE_MAX) {

      trace_indices[pusch_id] = trace_idx;

      ldpc_trace_entry_t *e = &ldpc_trace[trace_idx];

      e->call_id = trace_call_id;
      e->call_start_ns = trace_call_start_ns;

      e->frame = frame;
      e->slot = nr_tti_rx;
      e->nb_pusch = nb_pusch;

      e->pusch_id = pusch_id;
      e->ulsch_id = ULSCH_id;

      e->rnti = ulsch->rnti;

      e->A = TB_parameters->A;
      e->G = TB_parameters->G;

      e->mcs = TB_parameters->mcs;
      e->nb_rb = TB_parameters->nb_rb;
      e->Qm = TB_parameters->Qm;

      e->BG = TB_parameters->BG;
      e->C = TB_parameters->C;
      e->K = TB_parameters->K;
      e->Zc = TB_parameters->Z;
      e->F = TB_parameters->F;


      e->target_code_rate =
          harq_process->ulsch_pdu.target_code_rate;

      e->R = TB_parameters->R;
      e->max_ldpc_iterations = TB_parameters->max_ldpc_iterations;

      e->harq_pid = ulsch->harq_pid;
      e->harq_round = harq_process->round;
      e->rv = TB_parameters->rv_index;

      e->success = 0;
    }
    /* ---------- END EDO LDPC TRACE: one entry for this TB ---------- */
    


  }
  


  // original code, replaced by edo for profiling //int ret_decoder = phy_vars_gNB->nrLDPC_coding_interface.nrLDPC_coding_decoder(&slot_parameters);
  // START edo for ldpc profiling
#ifdef LDPC_CUDA
  /* EDO: snapshot the grant keys before the batched decoder runs. */
  uint16_t edo_completion_rnti[nb_pusch];
  uint8_t edo_completion_harq_pid[nb_pusch];
  for (int edo_i = 0; edo_i < nb_pusch; ++edo_i) {
    uint8_t edo_ulsch_id = ULSCH_ids[edo_i];
    NR_gNB_ULSCH_t *edo_ulsch = &phy_vars_gNB->ulsch[edo_ulsch_id];
    edo_completion_rnti[edo_i] = (uint16_t)edo_ulsch->rnti;
    edo_completion_harq_pid[edo_i] = (uint8_t)edo_ulsch->harq_pid;
  }
#endif

  uint64_t trace_decoder_start_ns = ldpc_trace_now_ns();

  int ret_decoder =
      phy_vars_gNB->nrLDPC_coding_interface.nrLDPC_coding_decoder(&slot_parameters);

  uint64_t trace_decoder_end_ns = ldpc_trace_now_ns();
#ifdef LDPC_CUDA
  /* EDO: the synchronous CUDA decoding interface has returned.
   * The low-level decoder must have completed/synchronized ALL GPU work
   * for this batch before we send any completion event.
   * One notification per transport block; do not gate on CRC success.
   * Errors are counted without putting logging on the decoder path.
   */
  static _Atomic uint64_t edo_completion_publish_errors = ATOMIC_VAR_INIT(0);
  for (int edo_i = 0; edo_i < nb_pusch; ++edo_i) {
    if (edo_ldpc_completion_notify_inline(
            (uint16_t)frame, (uint16_t)nr_tti_rx,
            edo_completion_rnti[edo_i], edo_completion_harq_pid[edo_i],
            trace_call_start_ns) != 0) {
      atomic_fetch_add_explicit(&edo_completion_publish_errors, 1,
                                memory_order_relaxed);
    }
  }
#endif
  for (int i = 0; i < nb_pusch; i++) {

    uint32_t idx = trace_indices[i];

    if (idx != UINT32_MAX) {
      ldpc_trace[idx].decoder_start_ns =
          trace_decoder_start_ns;

      ldpc_trace[idx].decoder_end_ns =
          trace_decoder_end_ns;
    }
  }
  // END edo for ldpc profiling
  // post decode
  for (uint8_t pusch_id = 0; pusch_id < nb_pusch; pusch_id++) {
    uint8_t ULSCH_id = ULSCH_ids[pusch_id];
    NR_gNB_ULSCH_t *ulsch = &phy_vars_gNB->ulsch[ULSCH_id];
    NR_UL_gNB_HARQ_t *harq_process = ulsch->harq_process;

    nrLDPC_TB_decoding_parameters_t *TB_parameters = &TBs[pusch_id];

    uint32_t offset = 0, r_offset = 0;
    LOG_D(PHY, "C = %d\n", TB_parameters->C);
    for (int r = 0; r < TB_parameters->C; r++) {
      LOG_D(PHY, "Segment %d %d\n", r, TB_parameters->decodeSuccess[r]);
      uint32_t seg_len = (harq_process->K >> 3) - (harq_process->F >> 3) - ((harq_process->C > 1) ? 3 : 0);
      if (TB_parameters->decodeSuccess[r]) {
        memcpy(harq_process->b + offset, harq_process->c + r_offset, seg_len);
      } else {
        LOG_D(PHY, "Segment %d/%d in error\n", r, TB_parameters->C);
      }
      offset += seg_len;
      r_offset += (harq_process->K >> 3);
    }
    bool crcok = (harq_process->processedSegments == TB_parameters->C);
    uint32_t idx = trace_indices[pusch_id];

    if (idx != UINT32_MAX)
      ldpc_trace[idx].success = crcok ? 1 : 0;

    if (!crcok)
      LOG_D(PHY, "ULSCH %d in error\n", ULSCH_id);
    merge_meas(&phy_vars_gNB->ts_deinterleave, &TB_parameters->ts_deinterleave);
    merge_meas(&phy_vars_gNB->ts_rate_unmatch, &TB_parameters->ts_rate_unmatch);
    merge_meas(&phy_vars_gNB->ts_seg_prep, &TB_parameters->ts_seg_prep);
    merge_meas(&phy_vars_gNB->ts_ldpc_decode, &TB_parameters->ts_ldpc_decode);
    harq_process->harq_to_be_cleared = false;
  }
  uint64_t trace_call_end_ns = ldpc_trace_now_ns();

  for (int i = 0; i < nb_pusch; i++) {

    uint32_t idx = trace_indices[i];

    if (idx != UINT32_MAX) {
      ldpc_trace[idx].call_end_ns =
          trace_call_end_ns;

      ldpc_trace[idx].decoder_ret =
          ret_decoder;
    }
  }

  return ret_decoder;
}
