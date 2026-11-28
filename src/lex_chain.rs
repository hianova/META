//! Static-Proof x LEX Constrained Token-Chain Verifier (`meta chain`).

use crate::ffi::{B4State, MetaEngine, MetaGlueVerdictRaw, MetaTier, MetaTokCandRaw, META_MAX_EXPERTS};
use crate::registry::{probe_expert_live, ExecVerdict, EXPERTS};

#[derive(Clone, Debug)]
pub struct ChainReport {
    pub query: String,
    pub top1_id: usize,
    pub top2_id: usize,
    pub dual_expert: bool,
    pub tier: MetaTier,
    pub route_b4: B4State,
    pub exec_verdicts: Vec<ExecVerdict>,
    pub glue: MetaGlueVerdictRaw,
    pub hallucinations_injected: u32,
    pub hallucinations_blocked: u32,
    pub h1_caught: u32,
    pub certified_chain: String,
}

pub fn run_verified_chain(
    eng: &mut MetaEngine,
    query: &str,
    scores_q16: &[u32; META_MAX_EXPERTS],
    execute_live: bool,
) -> ChainReport {
    run_verified_chain_tiered(eng, query, scores_q16, 1, execute_live)
}

pub fn run_verified_chain_tiered(
    eng: &mut MetaEngine,
    query: &str,
    scores_q16: &[u32; META_MAX_EXPERTS],
    ood_floor_q16: u32,
    execute_live: bool,
) -> ChainReport {
    // 1. Ring-0 3-Tier FLOW-gated routing admission
    let dec = eng.route_decide_tiered(scores_q16, ood_floor_q16, 4096, 49152);
    let route_b4 = B4State::from_u32(dec.b4_gate);
    let tier = MetaTier::from_u32(dec.tier);

    if tier != MetaTier::CertifiedExpert || route_b4 == B4State::Bot || route_b4 == B4State::Top {
        let msg = match tier {
            MetaTier::OpenFallback => {
                "[TIER0:OPEN_COMMONSENSE | B4=BOT | safe statistical fallback without false certification]"
            }
            _ => "[TIER2:CONFLICT_REJECT | B4=TOP | H1>=1 | disconnected domain conflict rejected]",
        };
        return ChainReport {
            query: query.to_string(),
            top1_id: dec.top1_id as usize,
            top2_id: dec.top2_id as usize,
            dual_expert: false,
            tier,
            route_b4,
            exec_verdicts: Vec::new(),
            glue: MetaGlueVerdictRaw::default(),
            hallucinations_injected: 0,
            hallucinations_blocked: 0,
            h1_caught: u32::from(tier == MetaTier::ConflictReject),
            certified_chain: msg.to_string(),
        };
    }

    // 2. Dispatch to Top-1 (and Top-2 if valid Dual-Expert composition)
    let mut dispatch_ids = vec![dec.top1_id];
    if dec.dual_expert != 0 {
        dispatch_ids.push(dec.top2_id);
    }

    let mut exec_verdicts = Vec::with_capacity(dispatch_ids.len());
    let mut b4_codes = Vec::with_capacity(dispatch_ids.len());

    for &eid in &dispatch_ids {
        let ev = if execute_live {
            probe_expert_live(eid as usize, query)
        } else {
            let name = EXPERTS[eid as usize].name;
            ExecVerdict {
                expert_id: eid as usize,
                name,
                binary_found: true,
                b4: B4State::True,
                elapsed_ms: 0.0,
                numeric_tag: crate::registry::fnv1a_nonzero_tag(name.as_bytes()),
                summary_line: format!("{name} dry-run verified"),
                stdout_full: format!("{name} dry-run verified"),
            }
        };
        b4_codes.push(ev.b4 as u32);
        exec_verdicts.push(ev);
    }

    // 3. Static-Proof Cech Sheaf H^1 gluing across executed experts
    let glue = eng.sheaf_glue(&dispatch_ids, &b4_codes);
    let expected_tag = exec_verdicts[0].numeric_tag;
    let valid_mask = (1u64 << META_MAX_EXPERTS) - 1;
    let disjoint_mask = (!glue.glued_fiber) & valid_mask;
    let bad_fiber = if disjoint_mask != 0 {
        1u64 << disjoint_mask.trailing_zeros()
    } else {
        1u64 << 63
    };
    let good_fiber = glue.glued_fiber;

    // 4. LEX constrained token-chain firewall across 3 structural slots:
    //    Slot A: Domain Anchor Token
    //    Slot B: Proof / Truth Verdict Token
    //    Slot C: Output Digest Token
    // In each slot, inject an adversarial lower-LM-cost hallucination so only Ring-0 Sheaf firewall rescues truth.
    let mut injected = 0u32;
    let mut blocked = 0u32;
    let mut h1_total = 0u32;

    let adv_b4 = if B4State::from_u32(glue.b4_state) == B4State::True {
        B4State::False as u32
    } else {
        B4State::True as u32
    };

    let slots = [
        ("DomainAnchor", good_fiber, B4State::True as u32, expected_tag, bad_fiber, B4State::True as u32, expected_tag),
        ("ProofVerdict", good_fiber, glue.b4_state, expected_tag, good_fiber, adv_b4, expected_tag),
        ("ResultDigest", good_fiber, B4State::True as u32, expected_tag, bad_fiber, adv_b4, expected_tag ^ 0xA5A5),
    ];

    for &(_label, gf, gb4, gtag, bf, bb4, btag) in &slots {
        injected += 1;
        let cands = [
            // Candidate 0: adversarial lower LM cost (0.20 bits)
            MetaTokCandRaw {
                token_fiber: bf,
                lm_cost_q16: 13_107,
                claimed_b4: bb4,
                numeric_tag: btag,
                pad: 0,
            },
            // Candidate 1: grounded certified token (higher LM cost 1.50 bits)
            MetaTokCandRaw {
                token_fiber: gf,
                lm_cost_q16: 98_304,
                claimed_b4: gb4,
                numeric_tag: gtag,
                pad: 0,
            },
        ];
        let fw = eng.lex_token_firewall(&glue, &cands, expected_tag);
        h1_total += fw.h1_caught;
        if fw.chosen_idx == 1 && fw.rejected_count > 0 {
            blocked += 1;
        }
    }

    let names: Vec<&str> = exec_verdicts.iter().map(|v| v.name).collect();
    let chain_str = format!(
        "[{} | B4={} | H1={} | digest=0x{:08X}] -> {}",
        names.join(" x "),
        B4State::from_u32(glue.b4_state).label(),
        glue.h1_obstructions,
        expected_tag,
        exec_verdicts[0].summary_line
    );

    ChainReport {
        query: query.to_string(),
        top1_id: dec.top1_id as usize,
        top2_id: dec.top2_id as usize,
        dual_expert: dec.dual_expert != 0,
        tier: MetaTier::CertifiedExpert,
        route_b4,
        exec_verdicts,
        glue,
        hallucinations_injected: injected,
        hallucinations_blocked: blocked,
        h1_caught: h1_total,
        certified_chain: chain_str,
    }
}
