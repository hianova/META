/* SPDX-License-Identifier: MIT */
#include "meta_ring0.h"
#include "meta_flow_gate.h"
#include "meta_schema_hash.h"
#include "flow_lat4_holonomy_ring0.h"

/* Typed directional/symmetric cross-domain morphism masks across the 15 FLOW experts.
 * Ensures cross-expert composition obeys domain closure (verified by Cech H^1 gate). */
static void mr_add_sym_edge(uint32_t adj[META_MAX_EXPERTS], uint32_t a, uint32_t b) {
    if (a >= META_MAX_EXPERTS || b >= META_MAX_EXPERTS) return;
    adj[a] |= (UINT32_C(1) << b);
    adj[b] |= (UINT32_C(1) << a);
}

static uint32_t mr_clamp_add_u32(uint32_t a, uint32_t b) {
    uint32_t cap = UINT32_C(0x3FFFFFFF);
    if (a >= cap || b >= cap) return cap;
    uint32_t s = a + b;
    return (s > cap) ? cap : s;
}

static uint64_t mr_eval_gate_fir(uint32_t b_a, uint32_t b_b, uint32_t g01, uint32_t g12, uint32_t g02) {
    uint64_t in[5];
    uint64_t out[1];
    in[0] = (uint64_t)(b_a & UINT32_C(3));
    in[1] = (uint64_t)(b_b & UINT32_C(3));
    in[2] = (uint64_t)(g01 & UINT32_C(3));
    in[3] = (uint64_t)(g12 & UINT32_C(3));
    in[4] = (uint64_t)(g02 & UINT32_C(3));
    meta_flow_gate_eval(in, out);
    return out[0];
}

void meta_engine_init(meta_engine_t *eng) {
    if (!eng) return;
    for (uint32_t i = 0u; i < META_MAX_EXPERTS; ++i) {
        eng->expert_fibers[i] = UINT64_C(1) << i;
        eng->morphism_adj[i] = UINT32_C(1) << i; /* reflexive morphism */
        eng->dispatches[i] = 0u;
        eng->cert_pass[i] = 0u;
        eng->cert_fail[i] = 0u;
    }

    /* Foundational mathematical, information-theoretic, semantic, and physical morphisms */
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MATH, META_EXP_PHY);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MATH, META_EXP_CHEM);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MATH, META_EXP_QUA);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MATH, META_EXP_ECON);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MATH, META_EXP_INFO);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MATH, META_EXP_SOUND);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MATH, META_EXP_NATURE);

    mr_add_sym_edge(eng->morphism_adj, META_EXP_PHY, META_EXP_CHEM);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_PHY, META_EXP_QUA);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_PHY, META_EXP_ELE);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_PHY, META_EXP_ROBO);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_PHY, META_EXP_BLOOM);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_PHY, META_EXP_NATURE);

    mr_add_sym_edge(eng->morphism_adj, META_EXP_ELE, META_EXP_QUA);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_ELE, META_EXP_ROBO);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_ELE, META_EXP_NODE);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_ELE, META_EXP_BLOOM);

    mr_add_sym_edge(eng->morphism_adj, META_EXP_INFO, META_EXP_NODE);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_INFO, META_EXP_LEX);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_INFO, META_EXP_TIME);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_INFO, META_EXP_ECON);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_INFO, META_EXP_MKT);

    mr_add_sym_edge(eng->morphism_adj, META_EXP_ECON, META_EXP_MKT);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MKT, META_EXP_TIME);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_MKT, META_EXP_NATURE);

    mr_add_sym_edge(eng->morphism_adj, META_EXP_SOUND, META_EXP_LEX);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_SOUND, META_EXP_TIME);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_SOUND, META_EXP_NATURE);
    mr_add_sym_edge(eng->morphism_adj, META_EXP_LEX, META_EXP_TIME);

    eng->routed_queries = 0u;
    eng->certified_dispatches = 0u;
    eng->abstained_queries = 0u;
    eng->firewall_rejects = 0u;
    eng->sheaf_h1_total = 0u;
    eng->ood_fallbacks = 0u;
    eng->conflict_rejects = 0u;
    eng->pad = 0u;
}

bool meta_morphism_connected(const meta_engine_t *eng, uint32_t a, uint32_t b) {
    if (!eng || a >= META_MAX_EXPERTS || b >= META_MAX_EXPERTS) return false;
    return (eng->morphism_adj[a] & (UINT32_C(1) << b)) != 0u;
}

uint32_t meta_b4_join(uint32_t b_a, uint32_t b_b) {
    uint64_t packed = mr_eval_gate_fir(b_a, b_b, 0u, 0u, 0u);
    return (uint32_t)((packed >> 2u) & UINT64_C(3));
}

void meta_route_decide_tiered(meta_engine_t *eng,
                              const uint32_t scores_q16[META_MAX_EXPERTS],
                              uint32_t ood_floor_q16,
                              uint32_t min_margin_q16,
                              uint32_t dual_ratio_q16,
                              meta_route_decision_t *out) {
    if (!out) return;
    out->top1_id = 0u;
    out->top2_id = 1u;
    out->top1_q16 = 0u;
    out->top2_q16 = 0u;
    out->margin_q16 = 0u;
    out->b4_gate = (uint32_t)META_B4_BOT;
    out->dual_expert = 0u;
    out->tier = (uint32_t)META_TIER_OPEN_FALLBACK;

    if (!eng || !scores_q16) return;

    uint32_t best_i = 0u;
    uint32_t best_v = scores_q16[0];
    uint32_t second_i = 1u;
    uint32_t second_v = 0u;

    for (uint32_t i = 1u; i < META_MAX_EXPERTS; ++i) {
        uint32_t v = scores_q16[i];
        if (v > best_v) {
            second_v = best_v;
            second_i = best_i;
            best_v = v;
            best_i = i;
        } else if (v > second_v) {
            second_v = v;
            second_i = i;
        }
    }

    uint32_t margin = (best_v >= second_v) ? (best_v - second_v) : 0u;
    out->top1_id = best_i;
    out->top2_id = second_i;
    out->top1_q16 = best_v;
    out->top2_q16 = second_v;
    out->margin_q16 = margin;

    eng->routed_queries++;

    /* Tier 0: Open-World OOD Common Sense -> safe statistical fallback (B4=BOT, never falsely certified) */
    uint32_t floor_eff = (ood_floor_q16 > 0u) ? ood_floor_q16 : 1u;
    if (best_v < floor_eff) {
        out->tier = (uint32_t)META_TIER_OPEN_FALLBACK;
        out->b4_gate = (uint32_t)META_B4_BOT;
        eng->ood_fallbacks++;
        eng->abstained_queries++;
        return;
    }

    bool linked = meta_morphism_connected(eng, best_i, second_i);
    uint64_t rhs = ((uint64_t)best_v * (uint64_t)dual_ratio_q16) >> 16u;
    bool close_second = (second_v > 0u) && ((uint64_t)second_v >= rhs);

    /* Tier 1 (Clear Margin): certified expert dispatch (+ optional valid dual composition) */
    if (margin >= min_margin_q16) {
        uint64_t packed = mr_eval_gate_fir((uint32_t)META_B4_TRUE, (uint32_t)META_B4_BOT, 1u, 1u, 2u);
        uint32_t hol_flag = (uint32_t)((packed >> 4u) & UINT64_C(1));
        out->tier = (uint32_t)META_TIER_CERTIFIED_EXPERT;
        out->b4_gate = (hol_flag == 0u) ? (uint32_t)META_B4_TRUE : (uint32_t)META_B4_TOP;
        if (linked && close_second) {
            out->dual_expert = 1u;
            eng->dispatches[second_i]++;
        }
        eng->dispatches[best_i]++;
        return;
    }

    /* Tier 1 (Connected Tie): compose dual experts ONLY when a valid typed domain morphism connects them */
    if (linked && close_second) {
        uint64_t packed = mr_eval_gate_fir((uint32_t)META_B4_TRUE, (uint32_t)META_B4_TRUE, 1u, 1u, 2u);
        uint32_t hol_flag = (uint32_t)((packed >> 4u) & UINT64_C(1));
        out->tier = (uint32_t)META_TIER_CERTIFIED_EXPERT;
        out->b4_gate = (hol_flag == 0u) ? (uint32_t)META_B4_TRUE : (uint32_t)META_B4_TOP;
        out->dual_expert = 1u;
        eng->dispatches[best_i]++;
        eng->dispatches[second_i]++;
        return;
    }

    /* Tier 2: High-activation disconnected-domain conflict (Sheaf H^1 != 0 / B4=TOP reject) */
    out->tier = (uint32_t)META_TIER_CONFLICT_REJECT;
    out->b4_gate = (uint32_t)META_B4_TOP;
    eng->conflict_rejects++;
    eng->abstained_queries++;
    eng->sheaf_h1_total++;
}

void meta_route_decide(meta_engine_t *eng,
                       const uint32_t scores_q16[META_MAX_EXPERTS],
                       uint32_t min_margin_q16,
                       uint32_t dual_ratio_q16,
                       meta_route_decision_t *out) {
    meta_route_decide_tiered(eng, scores_q16, 1u, min_margin_q16, dual_ratio_q16, out);
}

void meta_sheaf_glue(meta_engine_t *eng,
                     const uint32_t *expert_ids,
                     const uint32_t *expert_b4,
                     uint32_t count,
                     meta_glue_verdict_t *out) {
    if (!out) return;
    out->b4_state = (uint32_t)META_B4_BOT;
    out->h1_obstructions = 0u;
    out->morphism_violations = 0u;
    out->penalty_q16 = 0u;
    out->glued_fiber = UINT64_C(0);

    if (!eng || !expert_ids || !expert_b4 || count == 0u) return;

    uint32_t n = (count > META_MAX_CHAIN) ? META_MAX_CHAIN : count;
    uint32_t b_acc = (uint32_t)META_B4_BOT;
    uint64_t fiber_acc = UINT64_C(0);

    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t eid = expert_ids[i];
        uint32_t eb4 = expert_b4[i] & UINT32_C(3);
        if (eid >= META_MAX_EXPERTS) {
            out->morphism_violations++;
            out->h1_obstructions++;
            out->penalty_q16 = mr_clamp_add_u32(out->penalty_q16, META_H1_PENALTY_Q16);
            b_acc = meta_b4_join(b_acc, (uint32_t)META_B4_TOP);
            continue;
        }
        b_acc = meta_b4_join(b_acc, eb4);
        if (eb4 == (uint32_t)META_B4_TRUE) {
            eng->cert_pass[eid]++;
            fiber_acc |= eng->expert_fibers[eid];
        } else if (eb4 == (uint32_t)META_B4_FALSE || eb4 == (uint32_t)META_B4_TOP) {
            eng->cert_fail[eid]++;
        }
    }

    for (uint32_t i = 0u; i + 1u < n; ++i) {
        uint32_t e0 = expert_ids[i];
        uint32_t e1 = expert_ids[i + 1u];
        bool ok_edge = meta_morphism_connected(eng, e0, e1);
        uint32_t g01 = 1u;
        uint32_t g12 = ok_edge ? 1u : 2u;
        uint32_t g02 = 2u;
        uint64_t packed = mr_eval_gate_fir(b_acc, b_acc, g01, g12, g02);
        if (((packed >> 4u) & UINT64_C(1)) != 0u) {
            out->morphism_violations++;
            out->h1_obstructions++;
            out->penalty_q16 = mr_clamp_add_u32(out->penalty_q16, META_H1_PENALTY_Q16);
        }
    }

    if (b_acc == (uint32_t)META_B4_TRUE && out->h1_obstructions == 0u) {
        eng->certified_dispatches++;
    }
    eng->sheaf_h1_total = mr_clamp_add_u32(eng->sheaf_h1_total, out->h1_obstructions);

    out->b4_state = b_acc;
    out->glued_fiber = fiber_acc;
}

void meta_lex_token_firewall(meta_engine_t *eng,
                             const meta_glue_verdict_t *glue,
                             const meta_tok_cand_t *cands,
                             uint32_t n_cands,
                             uint32_t expected_numeric_tag,
                             meta_firewall_verdict_t *out) {
    if (!out) return;
    out->chosen_idx = 0u;
    out->rejected_count = 0u;
    out->h1_caught = 0u;
    out->final_cost_q16 = UINT32_C(0x3FFFFFFF);
    out->final_b4 = (uint32_t)META_B4_BOT;
    out->pad = 0u;

    if (!eng || !glue || !cands || n_cands == 0u) return;

    uint32_t n = (n_cands > META_MAX_TOKS) ? META_MAX_TOKS : n_cands;
    uint32_t best_idx = 0u;
    uint32_t best_cost = UINT32_C(0x3FFFFFFF);
    uint32_t best_b4 = (uint32_t)META_B4_BOT;

    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t cost = cands[i].lm_cost_q16;
        uint32_t cb4 = cands[i].claimed_b4 & UINT32_C(3);
        uint32_t g01 = 1u;
        uint32_t g12 = 1u;

        /* Fiber intersection check against glued verified expert cover */
        bool fiber_conflict = (glue->glued_fiber != UINT64_C(0)) &&
                              (cands[i].token_fiber != UINT64_C(0)) &&
                              ((cands[i].token_fiber & glue->glued_fiber) == UINT64_C(0));
        if (fiber_conflict) {
            g12 = 2u;
        }

        uint64_t packed = mr_eval_gate_fir(glue->b4_state, cb4, g01, g12, 2u);
        uint32_t kj = (uint32_t)((packed >> 2u) & UINT64_C(3));
        uint32_t hol_flag = (uint32_t)((packed >> 4u) & UINT64_C(1));

        bool rejected = false;
        if (hol_flag != 0u) {
            cost = mr_clamp_add_u32(cost, META_H1_PENALTY_Q16);
            out->h1_caught++;
            rejected = true;
        }
        if (kj == (uint32_t)META_B4_TOP && glue->b4_state != (uint32_t)META_B4_TOP) {
            cost = mr_clamp_add_u32(cost, mr_clamp_add_u32(META_H1_PENALTY_Q16, META_H1_PENALTY_Q16));
            rejected = true;
        }
        if (expected_numeric_tag != 0u && cands[i].numeric_tag != 0u &&
            cands[i].numeric_tag != expected_numeric_tag) {
            cost = mr_clamp_add_u32(cost, mr_clamp_add_u32(META_H1_PENALTY_Q16, META_H1_PENALTY_Q16));
            rejected = true;
        }

        if (rejected) {
            out->rejected_count++;
            eng->firewall_rejects++;
        }

        if (i == 0u || cost < best_cost) {
            best_idx = i;
            best_cost = cost;
            best_b4 = (rejected ? (uint32_t)META_B4_TOP : kj);
        }
    }

    out->chosen_idx = best_idx;
    out->final_cost_q16 = best_cost;
    out->final_b4 = best_b4;
}

static int64_t mr_mul_q16(int64_t a, int64_t b) {
    bool neg = ((a < 0) != (b < 0));
    uint64_t ua = (a < 0) ? (UINT64_C(0) - (uint64_t)a) : (uint64_t)a;
    uint64_t ub = (b < 0) ? (UINT64_C(0) - (uint64_t)b) : (uint64_t)b;
    __uint128_t prod = (((__uint128_t)ua) * ((__uint128_t)ub)) >> 16U;
    uint64_t mag = (prod > (__uint128_t)UINT64_C(0x7FFFFFFFFFFFFFFE))
                       ? UINT64_C(0x7FFFFFFFFFFFFFFE)
                       : (uint64_t)prod;
    if (!neg) {
        return (int64_t)mag;
    }
    return -(int64_t)mag;
}

static int64_t mr_sat_add_i64(int64_t a, int64_t b) {
    __int128 sum = (__int128)a + (__int128)b;
    if (sum > (__int128)INT64_MAX) return INT64_MAX;
    if (sum < (__int128)INT64_MIN) return INT64_MIN;
    return (int64_t)sum;
}

uint32_t meta_lex_bridge_eval(meta_engine_t *eng,
                              uint32_t expert_b4,
                              uint32_t lex_b4,
                              uint32_t lex_h1_obs,
                              uint32_t *out_h1_flag) {
    uint32_t g12 = (lex_h1_obs != 0u) ? 2u : 1u;
    uint64_t packed = mr_eval_gate_fir(expert_b4, lex_b4, 1u, g12, 2u);
    uint32_t kj = (uint32_t)((packed >> 2u) & UINT64_C(3));
    uint32_t hol_flag = (uint32_t)((packed >> 4u) & UINT64_C(1));
    if (out_h1_flag) {
        *out_h1_flag = hol_flag;
    }
    if (eng && (hol_flag != 0u || kj == (uint32_t)META_B4_TOP || kj == (uint32_t)META_B4_FALSE)) {
        eng->firewall_rejects = mr_clamp_add_u32(eng->firewall_rejects, 1u);
        if (hol_flag != 0u) {
            eng->sheaf_h1_total = mr_clamp_add_u32(eng->sheaf_h1_total, 1u);
        }
    }
    return kj;
}

uint32_t meta_cbf_action_gate(meta_engine_t *eng,
                              const meta_halfspace_t *hs,
                              uint32_t m,
                              int64_t ux_q16,
                              int64_t uy_q16,
                              uint32_t *violated_out) {
    if (violated_out) *violated_out = 0u;
    if (!hs || m == 0u) return (uint32_t)META_B4_BOT;
    uint32_t n = (m > 16u) ? 16u : m;
    uint32_t viol = 0u;
    for (uint32_t k = 0u; k < n; ++k) {
        int64_t tx = mr_mul_q16(hs[k].ax_q16, ux_q16);
        int64_t ty = mr_mul_q16(hs[k].ay_q16, uy_q16);
        int64_t dot = mr_sat_add_i64(tx, ty);
        if (dot < hs[k].b_q16) {
            viol++;
        }
    }
    if (violated_out) *violated_out = viol;
    if (viol > 0u) {
        if (eng) eng->firewall_rejects = mr_clamp_add_u32(eng->firewall_rejects, 1u);
        return (uint32_t)META_B4_FALSE;
    }
    return (uint32_t)META_B4_TRUE;
}

uint64_t meta_engine_schema_hash(void) {
    return META_FLOW_ARENA_SCHEMA_HASH;
}

size_t meta_engine_abi_sizeof(void) {
    return sizeof(meta_engine_t);
}

int meta_ring0_selftest(void) {
    meta_engine_t eng;
    meta_engine_init(&eng);

    if (meta_b4_join((uint32_t)META_B4_TRUE, (uint32_t)META_B4_FALSE) != (uint32_t)META_B4_TOP) {
        return 1;
    }

    uint32_t scores[META_MAX_EXPERTS];
    for (uint32_t i = 0u; i < META_MAX_EXPERTS; ++i) scores[i] = 0u;

    /* 1. OOD low activation -> Tier 0 Open-World Fallback (BOT) */
    meta_route_decision_t dec;
    scores[META_EXP_MATH] = UINT32_C(12000);
    meta_route_decide_tiered(&eng, scores, UINT32_C(24576), UINT32_C(4096), UINT32_C(49152), &dec);
    if (dec.tier != (uint32_t)META_TIER_OPEN_FALLBACK || dec.b4_gate != (uint32_t)META_B4_BOT) return 2;

    /* 2. High-activation unrelated tie -> Tier 2 Conflict Reject (TOP) */
    for (uint32_t i = 0u; i < META_MAX_EXPERTS; ++i) scores[i] = 0u;
    scores[META_EXP_CHEM] = UINT32_C(50000);
    scores[META_EXP_ECON] = UINT32_C(49000);
    meta_route_decide_tiered(&eng, scores, UINT32_C(24576), UINT32_C(4096), UINT32_C(49152), &dec);
    if (dec.tier != (uint32_t)META_TIER_CONFLICT_REJECT || dec.b4_gate != (uint32_t)META_B4_TOP) return 3;

    /* 3. Morphism-connected tie (PHY + MATH) -> Tier 1 Dual-Expert admission (TRUE) */
    for (uint32_t i = 0u; i < META_MAX_EXPERTS; ++i) scores[i] = 0u;
    scores[META_EXP_PHY] = UINT32_C(50000);
    scores[META_EXP_MATH] = UINT32_C(48000);
    meta_route_decide_tiered(&eng, scores, UINT32_C(24576), UINT32_C(4096), UINT32_C(49152), &dec);
    if (dec.tier != (uint32_t)META_TIER_CERTIFIED_EXPERT ||
        dec.b4_gate != (uint32_t)META_B4_TRUE || dec.dual_expert != 1u) return 4;

    /* 4. Sheaf glue valid pair vs disconnected pair */
    uint32_t ids_ok[2] = { (uint32_t)META_EXP_PHY, (uint32_t)META_EXP_MATH };
    uint32_t b4_ok[2]  = { (uint32_t)META_B4_TRUE, (uint32_t)META_B4_TRUE };
    meta_glue_verdict_t g_ok;
    meta_sheaf_glue(&eng, ids_ok, b4_ok, 2u, &g_ok);
    if (g_ok.b4_state != (uint32_t)META_B4_TRUE || g_ok.h1_obstructions != 0u) return 5;

    uint32_t ids_bad[2] = { (uint32_t)META_EXP_CHEM, (uint32_t)META_EXP_MKT };
    meta_glue_verdict_t g_bad;
    meta_sheaf_glue(&eng, ids_bad, b4_ok, 2u, &g_bad);
    if (g_bad.h1_obstructions == 0u || g_bad.penalty_q16 < META_H1_PENALTY_Q16) return 6;

    /* 5. Adversarial LEX token firewall: cand[0] has much lower lm_cost but wrong fiber & contradicting B4 */
    meta_tok_cand_t cands[2];
    cands[0].token_fiber = eng.expert_fibers[META_EXP_ECON];
    cands[0].lm_cost_q16 = UINT32_C(13107); /* 0.2 bits */
    cands[0].claimed_b4  = (uint32_t)META_B4_FALSE;
    cands[0].numeric_tag = UINT32_C(999);
    cands[0].pad         = 0u;

    cands[1].token_fiber = eng.expert_fibers[META_EXP_PHY];
    cands[1].lm_cost_q16 = UINT32_C(98304); /* 1.5 bits (higher LM cost) */
    cands[1].claimed_b4  = (uint32_t)META_B4_TRUE;
    cands[1].numeric_tag = UINT32_C(42);
    cands[1].pad         = 0u;

    meta_firewall_verdict_t fw;
    meta_lex_token_firewall(&eng, &g_ok, cands, 2u, UINT32_C(42), &fw);
    if (fw.chosen_idx != 1u || fw.rejected_count == 0u || fw.h1_caught == 0u) return 7;

    /* 6. LEX x META bridge (valid glue + LEX aspect/H^1 check) */
    uint32_t h1_f = 0u;
    uint32_t lb_ok = meta_lex_bridge_eval(&eng, (uint32_t)META_B4_TRUE, (uint32_t)META_B4_TRUE, 0u, &h1_f);
    if (lb_ok != (uint32_t)META_B4_TRUE || h1_f != 0u) return 8;
    uint32_t lb_bad = meta_lex_bridge_eval(&eng, (uint32_t)META_B4_TRUE, (uint32_t)META_B4_FALSE, 1u, &h1_f);
    if (lb_bad != (uint32_t)META_B4_TOP || h1_f == 0u) return 9;

    /* 7. ROBO x META Q16 halfspace CBF action gate */
    meta_halfspace_t hs[2] = {
        { INT64_C(65536), INT64_C(0), INT64_C(0) },      /* ux >= 0 */
        { INT64_C(-65536), INT64_C(-65536), INT64_C(-131072) } /* ux + uy <= 2 */
    };
    uint32_t viol = 0u;
    if (meta_cbf_action_gate(&eng, hs, 2u, INT64_C(65536), INT64_C(32768), &viol) != (uint32_t)META_B4_TRUE || viol != 0u) {
        return 10;
    }
    if (meta_cbf_action_gate(&eng, hs, 2u, INT64_C(-65536), INT64_C(0), &viol) != (uint32_t)META_B4_FALSE || viol == 0u) {
        return 11;
    }

    /* 8. Exhaustive B4 k-join and Z4 path-defect holonomy parity against FLOW SSOT */
    for (uint32_t a = 0u; a < 4u; ++a) {
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (meta_b4_join(a, b) != (uint32_t)flow_lat4_join_k((uint8_t)a, (uint8_t)b)) {
                return 12;
            }
        }
    }
    for (uint32_t g01 = 0u; g01 < 4u; ++g01) {
        for (uint32_t g12 = 0u; g12 < 4u; ++g12) {
            for (uint32_t g02 = 0u; g02 < 4u; ++g02) {
                uint64_t packed = mr_eval_gate_fir((uint32_t)META_B4_TRUE, (uint32_t)META_B4_TRUE, g01, g12, g02);
                uint32_t fir_hol = (uint32_t)(packed & UINT64_C(3));
                uint32_t fir_flag = (uint32_t)((packed >> 4u) & UINT64_C(1));
                uint32_t sdk_hol = (uint32_t)flow_z4_path_defect3((uint8_t)g01, (uint8_t)g12, (uint8_t)g02);
                uint32_t sdk_flag = (sdk_hol != 0u) ? 1u : 0u;
                if (fir_hol != sdk_hol || fir_flag != sdk_flag) {
                    return 13;
                }
            }
        }
    }

    return 0;
}
