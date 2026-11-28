/* SPDX-License-Identifier: MIT */
#ifndef META_RING0_H
#define META_RING0_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define META_MAX_EXPERTS    15u
#define META_MAX_CHAIN      4u
#define META_MAX_TOKS       32u
#define META_H1_PENALTY_Q16 UINT32_C(196608) /* 3.0 bits in Q16 */
#define META_ARENA_MAGIC    UINT32_C(0x4154454D) /* "META" */
#define META_ARENA_VERSION  UINT32_C(1)
#define META_WIRE_MAX_BYTES 8192u

typedef enum {
    META_EXP_MATH   = 0u,
    META_EXP_PHY    = 1u,
    META_EXP_CHEM   = 2u,
    META_EXP_QUA    = 3u,
    META_EXP_ELE    = 4u,
    META_EXP_ROBO   = 5u,
    META_EXP_ECON   = 6u,
    META_EXP_MKT    = 7u,
    META_EXP_INFO   = 8u,
    META_EXP_NODE   = 9u,
    META_EXP_SOUND  = 10u,
    META_EXP_NATURE = 11u,
    META_EXP_BLOOM  = 12u,
    META_EXP_LEX    = 13u,
    META_EXP_TIME   = 14u
} meta_expert_id_t;

typedef enum {
    META_B4_BOT   = 0u,
    META_B4_FALSE = 1u,
    META_B4_TRUE  = 2u,
    META_B4_TOP   = 3u
} meta_b4_t;

typedef enum {
    META_TIER_OPEN_FALLBACK    = 0u,
    META_TIER_CERTIFIED_EXPERT = 1u,
    META_TIER_CONFLICT_REJECT  = 2u
} meta_tier_t;

typedef struct {
    uint32_t top1_id;
    uint32_t top2_id;
    uint32_t top1_q16;
    uint32_t top2_q16;
    uint32_t margin_q16;
    uint32_t b4_gate;
    uint32_t dual_expert;
    uint32_t tier;
} meta_route_decision_t;

typedef struct {
    uint32_t b4_state;
    uint32_t h1_obstructions;
    uint32_t morphism_violations;
    uint32_t penalty_q16;
    uint64_t glued_fiber;
} meta_glue_verdict_t;

typedef struct {
    uint64_t token_fiber;
    uint32_t lm_cost_q16;
    uint32_t claimed_b4;
    uint32_t numeric_tag;
    uint32_t pad;
} meta_tok_cand_t;

typedef struct {
    uint32_t chosen_idx;
    uint32_t rejected_count;
    uint32_t h1_caught;
    uint32_t final_cost_q16;
    uint32_t final_b4;
    uint32_t pad;
} meta_firewall_verdict_t;

typedef struct {
    uint64_t expert_fibers[META_MAX_EXPERTS];
    uint32_t morphism_adj[META_MAX_EXPERTS];
    uint32_t dispatches[META_MAX_EXPERTS];
    uint32_t cert_pass[META_MAX_EXPERTS];
    uint32_t cert_fail[META_MAX_EXPERTS];
    uint32_t routed_queries;
    uint32_t certified_dispatches;
    uint32_t abstained_queries;
    uint32_t firewall_rejects;
    uint32_t sheaf_h1_total;
    uint32_t ood_fallbacks;
    uint32_t conflict_rejects;
    uint32_t pad;
} meta_engine_t;

typedef struct {
    int64_t ax_q16;
    int64_t ay_q16;
    int64_t b_q16;
} meta_halfspace_t;

void meta_engine_init(meta_engine_t *eng);

bool meta_morphism_connected(const meta_engine_t *eng, uint32_t a, uint32_t b);

uint32_t meta_b4_join(uint32_t b_a, uint32_t b_b);

void meta_route_decide_tiered(meta_engine_t *eng,
                              const uint32_t scores_q16[META_MAX_EXPERTS],
                              uint32_t ood_floor_q16,
                              uint32_t min_margin_q16,
                              uint32_t dual_ratio_q16,
                              meta_route_decision_t *out);

void meta_route_decide(meta_engine_t *eng,
                       const uint32_t scores_q16[META_MAX_EXPERTS],
                       uint32_t min_margin_q16,
                       uint32_t dual_ratio_q16,
                       meta_route_decision_t *out);

void meta_sheaf_glue(meta_engine_t *eng,
                     const uint32_t *expert_ids,
                     const uint32_t *expert_b4,
                     uint32_t count,
                     meta_glue_verdict_t *out);

void meta_lex_token_firewall(meta_engine_t *eng,
                             const meta_glue_verdict_t *glue,
                             const meta_tok_cand_t *cands,
                             uint32_t n_cands,
                             uint32_t expected_numeric_tag,
                             meta_firewall_verdict_t *out);

uint32_t meta_lex_bridge_eval(meta_engine_t *eng,
                              uint32_t expert_b4,
                              uint32_t lex_b4,
                              uint32_t lex_h1_obs,
                              uint32_t *out_h1_flag);

uint32_t meta_cbf_action_gate(meta_engine_t *eng,
                              const meta_halfspace_t *hs,
                              uint32_t m,
                              int64_t ux_q16,
                              int64_t uy_q16,
                              uint32_t *violated_out);

bool meta_arena_snapshot_pack(const meta_engine_t *eng,
                              uint8_t *out,
                              size_t out_cap,
                              size_t *out_len);

bool meta_arena_snapshot_unpack(const uint8_t *in,
                                size_t in_len,
                                meta_engine_t *eng_out);

uint64_t meta_engine_schema_hash(void);
size_t   meta_engine_abi_sizeof(void);
int      meta_ring0_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* META_RING0_H */
