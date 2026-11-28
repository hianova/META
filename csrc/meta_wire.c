/* SPDX-License-Identifier: MIT */
#include "meta_ring0.h"
#include "meta_flow_arena.h"
#include "flow_wire_pack.h"

/* Canonical "FLWA" Sparse 64-Byte Cell Arena Persistence for META Router State.
 * Decouples 64B hardware-aligned runtime structs from compact wire telemetry via FLOW SDK. */

static void mw_write_tag(uint8_t dst[16], uint32_t idx) {
    for (uint32_t i = 0u; i < 16u; ++i) dst[i] = 0u;
    dst[0] = (uint8_t)'E';
    dst[1] = (uint8_t)'X';
    dst[2] = (uint8_t)'P';
    dst[3] = (uint8_t)('0' + (idx / 10u));
    dst[4] = (uint8_t)('0' + (idx % 10u));
}

bool meta_arena_snapshot_pack(const meta_engine_t *eng,
                              uint8_t *out,
                              size_t out_cap,
                              size_t *out_len) {
    if (!eng || !out || !out_len) return false;
    uint64_t cells[META_FLOW_ARENA_TOTAL_CELLS][8];
    for (size_t c = 0u; c < META_FLOW_ARENA_TOTAL_CELLS; ++c) {
        for (size_t w = 0u; w < 8u; ++w) {
            cells[c][w] = UINT64_C(0);
        }
    }

    meta_hdr_cell_t hdr;
    hdr.magic_u32 = META_ARENA_MAGIC;
    hdr.version_u32 = META_ARENA_VERSION;
    hdr.schema_hash = META_FLOW_ARENA_SCHEMA_HASH;
    hdr.expert_count = META_MAX_EXPERTS;
    hdr.routed_queries = eng->routed_queries;
    hdr.certified_dispatches = eng->certified_dispatches;
    hdr.abstained_queries = eng->abstained_queries;
    hdr.firewall_rejects = eng->firewall_rejects;
    hdr.sheaf_h1_obstructions = eng->sheaf_h1_total;
    hdr.flags_u32 = eng->ood_fallbacks;
    hdr.pad_tail[0] = eng->conflict_rejects;
    for (size_t i = 1u; i < 5u; ++i) hdr.pad_tail[i] = 0u;
    meta_flow_arena_hdr_pack(cells[META_FLOW_ARENA_SLOT_HDR_BASE], &hdr);

    for (uint32_t i = 0u; i < META_MAX_EXPERTS; ++i) {
        meta_expert_cell_t ec;
        mw_write_tag(ec.name_ch, i);
        ec.domain_fiber = eng->expert_fibers[i];
        ec.morphism_mask = eng->morphism_adj[i];
        ec.dispatches = eng->dispatches[i];
        ec.cert_pass = eng->cert_pass[i];
        ec.cert_fail = eng->cert_fail[i];
        ec.last_b4 = (uint32_t)META_B4_BOT;
        for (size_t p = 0u; p < 5u; ++p) ec.pad_tail[p] = 0u;
        meta_flow_arena_expert_pack(cells[META_FLOW_ARENA_SLOT_EXPERTS_BASE + i], &ec);
    }

    return flow_arena_pack_cells((const uint64_t (*)[8])cells,
                                 META_FLOW_ARENA_TOTAL_CELLS,
                                 out,
                                 out_cap,
                                 out_len);
}

bool meta_arena_snapshot_unpack(const uint8_t *in,
                                size_t in_len,
                                meta_engine_t *eng_out) {
    if (!in || !eng_out) return false;
    uint64_t cells[META_FLOW_ARENA_TOTAL_CELLS][8];
    uint32_t n_cells = 0u;
    if (!flow_arena_unpack_cells(in, in_len, cells, META_FLOW_ARENA_TOTAL_CELLS, &n_cells)) {
        return false;
    }
    if (n_cells != META_FLOW_ARENA_TOTAL_CELLS) return false;

    meta_hdr_cell_t hdr;
    meta_flow_arena_hdr_unpack(cells[META_FLOW_ARENA_SLOT_HDR_BASE], &hdr);
    if (hdr.magic_u32 != META_ARENA_MAGIC ||
        hdr.schema_hash != META_FLOW_ARENA_SCHEMA_HASH ||
        hdr.expert_count != META_MAX_EXPERTS) {
        return false;
    }

    eng_out->routed_queries = hdr.routed_queries;
    eng_out->certified_dispatches = hdr.certified_dispatches;
    eng_out->abstained_queries = hdr.abstained_queries;
    eng_out->firewall_rejects = hdr.firewall_rejects;
    eng_out->sheaf_h1_total = hdr.sheaf_h1_obstructions;
    eng_out->ood_fallbacks = hdr.flags_u32;
    eng_out->conflict_rejects = hdr.pad_tail[0];
    eng_out->pad = 0u;

    for (uint32_t i = 0u; i < META_MAX_EXPERTS; ++i) {
        meta_expert_cell_t ec;
        meta_flow_arena_expert_unpack(cells[META_FLOW_ARENA_SLOT_EXPERTS_BASE + i], &ec);
        eng_out->expert_fibers[i] = ec.domain_fiber;
        eng_out->morphism_adj[i] = ec.morphism_mask;
        eng_out->dispatches[i] = ec.dispatches;
        eng_out->cert_pass[i] = ec.cert_pass;
        eng_out->cert_fail[i] = ec.cert_fail;
    }
    return true;
}
