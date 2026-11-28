//! Safe FFI bindings to the Pure-GPR Ring-0 `meta_ring0` C17 gate & sheaf kernel.
#![allow(dead_code)]

use std::mem::size_of;

include!(concat!(env!("OUT_DIR"), "/meta_flow_const.rs"));

pub const META_MAX_EXPERTS: usize = 15;
pub const META_MAX_CHAIN: usize = 4;
pub const META_MAX_TOKS: usize = 32;
pub const META_H1_PENALTY_Q16: u32 = 196_608;
pub const META_WIRE_MAX_BYTES: usize = 8192;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum B4State {
    Bot = 0,
    False = 1,
    True = 2,
    Top = 3,
}

impl B4State {
    pub fn from_u32(v: u32) -> Self {
        match v & 3 {
            1 => Self::False,
            2 => Self::True,
            3 => Self::Top,
            _ => Self::Bot,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bot => "BOT",
            Self::False => "F",
            Self::True => "T",
            Self::Top => "TOP",
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaTier {
    OpenFallback = 0,
    CertifiedExpert = 1,
    ConflictReject = 2,
}

impl MetaTier {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::CertifiedExpert,
            2 => Self::ConflictReject,
            _ => Self::OpenFallback,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenFallback => "TIER0:OPEN_FALLBACK",
            Self::CertifiedExpert => "TIER1:CERTIFIED",
            Self::ConflictReject => "TIER2:CONFLICT_REJECT",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaRouteDecisionRaw {
    pub top1_id: u32,
    pub top2_id: u32,
    pub top1_q16: u32,
    pub top2_q16: u32,
    pub margin_q16: u32,
    pub b4_gate: u32,
    pub dual_expert: u32,
    pub tier: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaGlueVerdictRaw {
    pub b4_state: u32,
    pub h1_obstructions: u32,
    pub morphism_violations: u32,
    pub penalty_q16: u32,
    pub glued_fiber: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaTokCandRaw {
    pub token_fiber: u64,
    pub lm_cost_q16: u32,
    pub claimed_b4: u32,
    pub numeric_tag: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaFirewallVerdictRaw {
    pub chosen_idx: u32,
    pub rejected_count: u32,
    pub h1_caught: u32,
    pub final_cost_q16: u32,
    pub final_b4: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaHalfspaceRaw {
    pub ax_q16: i64,
    pub ay_q16: i64,
    pub b_q16: i64,
}

#[repr(C)]
pub struct MetaEngineRaw {
    pub expert_fibers: [u64; META_MAX_EXPERTS],
    pub morphism_adj: [u32; META_MAX_EXPERTS],
    pub dispatches: [u32; META_MAX_EXPERTS],
    pub cert_pass: [u32; META_MAX_EXPERTS],
    pub cert_fail: [u32; META_MAX_EXPERTS],
    pub routed_queries: u32,
    pub certified_dispatches: u32,
    pub abstained_queries: u32,
    pub firewall_rejects: u32,
    pub sheaf_h1_total: u32,
    pub ood_fallbacks: u32,
    pub conflict_rejects: u32,
    pub pad: u32,
}

extern "C" {
    fn meta_engine_init(eng: *mut MetaEngineRaw);
    fn meta_morphism_connected(eng: *const MetaEngineRaw, a: u32, b: u32) -> bool;
    fn meta_b4_join(b_a: u32, b_b: u32) -> u32;
    fn meta_route_decide_tiered(
        eng: *mut MetaEngineRaw,
        scores_q16: *const u32,
        ood_floor_q16: u32,
        min_margin_q16: u32,
        dual_ratio_q16: u32,
        out: *mut MetaRouteDecisionRaw,
    );
    fn meta_route_decide(
        eng: *mut MetaEngineRaw,
        scores_q16: *const u32,
        min_margin_q16: u32,
        dual_ratio_q16: u32,
        out: *mut MetaRouteDecisionRaw,
    );
    fn meta_sheaf_glue(
        eng: *mut MetaEngineRaw,
        expert_ids: *const u32,
        expert_b4: *const u32,
        count: u32,
        out: *mut MetaGlueVerdictRaw,
    );
    fn meta_lex_token_firewall(
        eng: *mut MetaEngineRaw,
        glue: *const MetaGlueVerdictRaw,
        cands: *const MetaTokCandRaw,
        n_cands: u32,
        expected_numeric_tag: u32,
        out: *mut MetaFirewallVerdictRaw,
    );
    fn meta_lex_bridge_eval(
        eng: *mut MetaEngineRaw,
        expert_b4: u32,
        lex_b4: u32,
        lex_h1_obs: u32,
        out_h1_flag: *mut u32,
    ) -> u32;
    fn meta_cbf_action_gate(
        eng: *mut MetaEngineRaw,
        hs: *const MetaHalfspaceRaw,
        m: u32,
        ux_q16: i64,
        uy_q16: i64,
        violated_out: *mut u32,
    ) -> u32;
    fn meta_arena_snapshot_pack(
        eng: *const MetaEngineRaw,
        out: *mut u8,
        out_cap: usize,
        out_len: *mut usize,
    ) -> bool;
    fn meta_arena_snapshot_unpack(
        input: *const u8,
        in_len: usize,
        eng_out: *mut MetaEngineRaw,
    ) -> bool;
    fn meta_engine_schema_hash() -> u64;
    fn meta_engine_abi_sizeof() -> usize;
    fn meta_ring0_selftest() -> i32;
}

pub struct MetaEngine {
    raw: Box<MetaEngineRaw>,
}

impl Default for MetaEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MetaEngine {
    pub fn check_abi_parity() {
        // SAFETY: pure C getters returning compile-time constants.
        let c_hash = unsafe { meta_engine_schema_hash() };
        let c_size = unsafe { meta_engine_abi_sizeof() };
        assert_eq!(
            c_hash, META_EXPECTED_SCHEMA_HASH,
            "FLOW SCHEMA_HASH mismatch: C=0x{c_hash:016X} Rust=0x{META_EXPECTED_SCHEMA_HASH:016X}"
        );
        assert_eq!(
            c_size,
            size_of::<MetaEngineRaw>(),
            "ABI size mismatch: C={c_size} Rust={}",
            size_of::<MetaEngineRaw>()
        );
    }

    pub fn new() -> Self {
        Self::check_abi_parity();
        // SAFETY: zero-initialized plain integer struct followed by `meta_engine_init`.
        let mut raw = Box::new(unsafe { std::mem::zeroed::<MetaEngineRaw>() });
        // SAFETY: `raw` points to valid `MetaEngineRaw`.
        unsafe { meta_engine_init(raw.as_mut()) };
        Self { raw }
    }

    pub fn selftest() -> bool {
        Self::check_abi_parity();
        // SAFETY: pure C self-test with stack-local struct.
        unsafe { meta_ring0_selftest() == 0 }
    }

    pub fn schema_hash() -> u64 {
        // SAFETY: pure C constant getter.
        unsafe { meta_engine_schema_hash() }
    }

    pub fn abi_sizeof() -> usize {
        // SAFETY: pure C `sizeof` getter.
        unsafe { meta_engine_abi_sizeof() }
    }

    pub fn expert_fiber(&self, idx: usize) -> u64 {
        self.raw.expert_fibers[idx]
    }

    pub fn morphism_connected(&self, a: u32, b: u32) -> bool {
        // SAFETY: shared reference to initialized `MetaEngineRaw`.
        unsafe { meta_morphism_connected(self.raw.as_ref(), a, b) }
    }

    pub fn b4_join(a: B4State, b: B4State) -> B4State {
        // SAFETY: pure bitwise FIR call.
        B4State::from_u32(unsafe { meta_b4_join(a as u32, b as u32) })
    }

    pub fn route_decide_tiered(
        &mut self,
        scores_q16: &[u32; META_MAX_EXPERTS],
        ood_floor_q16: u32,
        min_margin_q16: u32,
        dual_ratio_q16: u32,
    ) -> MetaRouteDecisionRaw {
        let mut out = MetaRouteDecisionRaw::default();
        // SAFETY: fixed-size arrays and valid mutable output struct.
        unsafe {
            meta_route_decide_tiered(
                self.raw.as_mut(),
                scores_q16.as_ptr(),
                ood_floor_q16,
                min_margin_q16,
                dual_ratio_q16,
                &mut out,
            );
        }
        out
    }

    pub fn route_decide(
        &mut self,
        scores_q16: &[u32; META_MAX_EXPERTS],
        min_margin_q16: u32,
        dual_ratio_q16: u32,
    ) -> MetaRouteDecisionRaw {
        self.route_decide_tiered(scores_q16, 1, min_margin_q16, dual_ratio_q16)
    }

    pub fn sheaf_glue(&mut self, expert_ids: &[u32], expert_b4: &[u32]) -> MetaGlueVerdictRaw {
        let n = usize::min(expert_ids.len(), expert_b4.len()) as u32;
        let mut out = MetaGlueVerdictRaw::default();
        // SAFETY: bounded length `n <= min(ids.len(), b4.len())`.
        unsafe {
            meta_sheaf_glue(
                self.raw.as_mut(),
                expert_ids.as_ptr(),
                expert_b4.as_ptr(),
                n,
                &mut out,
            );
        }
        out
    }

    pub fn lex_token_firewall(
        &mut self,
        glue: &MetaGlueVerdictRaw,
        cands: &[MetaTokCandRaw],
        expected_numeric_tag: u32,
    ) -> MetaFirewallVerdictRaw {
        let mut out = MetaFirewallVerdictRaw::default();
        let n = u32::try_from(cands.len()).unwrap_or(u32::MAX);
        // SAFETY: valid struct pointers and slice length.
        unsafe {
            meta_lex_token_firewall(
                self.raw.as_mut(),
                glue,
                cands.as_ptr(),
                n,
                expected_numeric_tag,
                &mut out,
            );
        }
        out
    }

    pub fn lex_bridge_eval(&mut self, expert_b4: B4State, lex_b4: B4State, lex_h1_obs: u32) -> (B4State, bool) {
        let mut h1_flag = 0u32;
        // SAFETY: valid mutable pointers to `MetaEngineRaw` and stack `u32`.
        let st = unsafe {
            meta_lex_bridge_eval(
                self.raw.as_mut(),
                expert_b4 as u32,
                lex_b4 as u32,
                lex_h1_obs,
                &mut h1_flag,
            )
        };
        (B4State::from_u32(st), h1_flag != 0)
    }

    pub fn cbf_action_gate(
        &mut self,
        hs: &[MetaHalfspaceRaw],
        ux_q16: i64,
        uy_q16: i64,
    ) -> (B4State, u32) {
        let mut viol = 0u32;
        let m = u32::try_from(hs.len()).unwrap_or(u32::MAX);
        // SAFETY: slice pointer bounded by `m`.
        let st = unsafe {
            meta_cbf_action_gate(
                self.raw.as_mut(),
                hs.as_ptr(),
                m,
                ux_q16,
                uy_q16,
                &mut viol,
            )
        };
        (B4State::from_u32(st), viol)
    }

    pub fn snapshot_pack_flwa(&self) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; META_WIRE_MAX_BYTES];
        let mut out_len = 0usize;
        // SAFETY: initialized `MetaEngineRaw`, valid output buffer and length out-ptr.
        let ok = unsafe {
            meta_arena_snapshot_pack(self.raw.as_ref(), buf.as_mut_ptr(), buf.len(), &mut out_len)
        };
        if !ok || out_len > buf.len() {
            return Err("FLWA snapshot pack failed".to_string());
        }
        buf.truncate(out_len);
        Ok(buf)
    }

    pub fn snapshot_unpack_flwa(bytes: &[u8]) -> Result<Self, String> {
        let mut eng = Self::new();
        // SAFETY: valid byte slice and mutable initialized `MetaEngineRaw`.
        let ok = unsafe { meta_arena_snapshot_unpack(bytes.as_ptr(), bytes.len(), eng.raw.as_mut()) };
        if !ok {
            return Err("FLWA snapshot unpack failed (magic/schema/checksum mismatch)".to_string());
        }
        Ok(eng)
    }

    pub fn stats(&self) -> (u32, u32, u32, u32, u32) {
        (
            self.raw.routed_queries,
            self.raw.certified_dispatches,
            self.raw.abstained_queries,
            self.raw.firewall_rejects,
            self.raw.sheaf_h1_total,
        )
    }
}
