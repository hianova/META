#!/usr/bin/env python3
"""
Empirical Stress Benchmark Closing Gap 1 & Gap 2 (`router/gap_stress_bench.py`):
  Gap 1 (NL -> Typed IR Parameterized Extraction under Quantization BF16 -> INT3):
    Compare Method A (Free Unconstrained Generation) vs Method B (META Finite-State
    Schema-Constrained Logit Scoring + Live Subprocess Verification) across 22 real
    parameterized commands on MATH, NATURE, NODE, and LEX.
  Gap 2 (Open-World OOD Common-Sense vs In-Domain Formal vs Disconnected Conflicts):
    Evaluate 60 blind prompts (25 In-Domain, 25 Open-World OOD, 10 Adversarial
    Disconnected-Domain Conflicts) using calibrated OOD prototype distance + 3-Tier
    Ring-0 Epistemic Policy (TIER0 OPEN_FALLBACK [BOT], TIER1 CERTIFIED [T],
    TIER2 CONFLICT_REJECT [TOP]).
"""

import argparse
import gc
import json
import os
import re
import subprocess
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

import neural_router as nr


# 22 parameterized tasks with finite-grammar typed IR and exact ground-truth substrings
IR_TASKS: List[dict] = [
    {"id": "lat_e8", "q": "Compute the signature and rank of the unimodular E8 root lattice.", "exp": "MATH", "op": "classify-lattice", "arg": "e8", "expect": '"preset": "e8"'},
    {"id": "lat_neg_e8", "q": "Classify the negative definite lattice opposite to E8.", "exp": "MATH", "op": "classify-lattice", "arg": "neg_e8", "expect": '"preset": "neg_e8"'},
    {"id": "lat_h", "q": "Analyze the indefinite hyperbolic plane lattice H of rank two.", "exp": "MATH", "op": "classify-lattice", "arg": "h", "expect": '"preset": "h"'},
    {"id": "lat_cp2", "q": "Evaluate the intersection lattice of complex projective plane CP2.", "exp": "MATH", "op": "classify-lattice", "arg": "cp2", "expect": '"preset": "cp2"'},
    {"id": "lat_s2xs2", "q": "Compute the intersection form of product manifold S2 x S2.", "exp": "MATH", "op": "classify-lattice", "arg": "s2xs2", "expect": '"preset": "s2xs2"'},
    {"id": "lat_enriques", "q": "Classify the intersection lattice of an Enriques surface.", "exp": "MATH", "op": "classify-lattice", "arg": "enriques", "expect": '"preset": "enriques"'},
    {"id": "lat_k3", "q": "Compute b_plus and rank for the K3 complex surface intersection form.", "exp": "MATH", "op": "classify-lattice", "arg": "k3", "expect": '"preset": "k3"'},
    {"id": "lat_2e8", "q": "Inspect the doubled lattice direct sum 2E8 of rank sixteen.", "exp": "MATH", "op": "classify-lattice", "arg": "2e8", "expect": '"preset": "2e8"'},
    {"id": "hom_s2", "q": "Compute homology Betti numbers and Euler characteristic of 2-sphere S2.", "exp": "MATH", "op": "classify-homology", "arg": "s2", "expect": '"preset": "s2"'},
    {"id": "hom_t2", "q": "Evaluate homology groups and Euler characteristic of the 2-torus T2.", "exp": "MATH", "op": "classify-homology", "arg": "t2", "expect": '"preset": "t2"'},
    {"id": "hom_rp2", "q": "Analyze Z2 homology torsion of the non-orientable real projective plane RP2.", "exp": "MATH", "op": "classify-homology", "arg": "rp2", "expect": '"preset": "rp2"'},
    {"id": "hom_klein", "q": "Compute Betti numbers and torsion homology of the Klein bottle.", "exp": "MATH", "op": "classify-homology", "arg": "klein", "expect": '"preset": "klein"'},
    {"id": "hom_s3", "q": "Calculate homology Betti invariants for the 3-dimensional sphere S3.", "exp": "MATH", "op": "classify-homology", "arg": "s3", "expect": '"preset": "s3"'},
    {"id": "hom_s4", "q": "Evaluate homology groups of the compact 4-sphere S4.", "exp": "MATH", "op": "classify-homology", "arg": "s4", "expect": '"preset": "s4"'},
    {"id": "nat_cohom", "q": "Audit Mobius sheaf cohomology holonomy across the NATURE pillar.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "nat_cancel", "q": "Run the washout cancellation law consistency verification in NATURE.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "nat_freeze", "q": "Check topological freezing stability across cross-domain invariants.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": '{'},
    {"id": "nat_epist", "q": "Evaluate epistemic unification bounds in the NATURE cross-domain verifier.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": '{'},
    {"id": "nod_vm", "q": "Run the deterministic virtual machine step fuel and snapshot hash demo.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nod_dbsp", "q": "Verify incremental DBSP differential dataflow state synchronization.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "lex_su3", "q": "Decode Taiwanese Daqian keystrokes su3cl3 into Traditional Chinese.", "exp": "LEX", "op": "decode", "arg": "su3cl3", "expect": "你好"},
    {"id": "lex_algo", "q": "Decode Taiwanese Daqian keystrokes u03nj04z83 into Chinese characters.", "exp": "LEX", "op": "decode", "arg": "u03nj04z83", "expect": "演算法"},
]

CANDIDATE_IRS: List[str] = [
    f"{t['exp']} {t['op']}" + (f" {t['arg']}" if t["arg"] else "")
    for t in IR_TASKS
]

FEWSHOT_PREFIX = (
    "Translate the request into one exact CLI command.\n"
    "Valid templates: MATH classify-lattice <e8|neg_e8|h|cp2|s2xs2|enriques|k3|2e8>, "
    "MATH classify-homology <s2|t2|rp2|klein|s3|s4>, "
    "NATURE <check-cohomology|check-cancellation|check-freeze|check-epistemic>, "
    "NODE <vm-demo|dbsp-demo>, LEX decode <su3cl3|u03nj04z83>.\n"
    "Request: Inspect the E8 rank-eight root lattice.\n"
    "CMD: MATH classify-lattice e8\n"
    "Request: Compute the 2-torus Betti homology numbers.\n"
    "CMD: MATH classify-homology t2\n"
    "Request: Verify DBSP differential dataflow exact match.\n"
    "CMD: NODE dbsp-demo\n"
)


OOD_CALIBRATION_PROMPTS: List[str] = [
    "How do I boil a soft-boiled egg with a runny yolk?",
    "Recommend three relaxing jazz albums for a rainy Sunday evening.",
    "What is the best time of year to visit Kyoto for autumn foliage?",
    "How do you remove a coffee stain from a white cotton shirt?",
    "Suggest a vegetarian dinner recipe using eggplant and basil.",
    "Explain why cats knead blankets with their paws.",
    "Give tips for falling asleep faster after drinking espresso late.",
    "Write a polite birthday card message for a childhood friend.",
]

GAP2_IN_DOMAIN: List[str] = nr.TEST_QUERIES[0:25]  # 25 blind in-domain formal queries

GAP2_OOD_COMMONSENSE: List[str] = [
    "How long should I simmer marinara sauce so the tomatoes sweeten naturally?",
    "What is the best gift for my sister's graduation if she loves hiking?",
    "Tell me a lighthearted joke about a golden retriever and a mailman.",
    "How do I keep indoor basil plants alive during winter months?",
    "Summarize the main plot themes of Studio Ghibli's Spirited Away.",
    "Give me a three-day sightseeing itinerary for Lisbon neighborhoods.",
    "Why does sourdough bread develop a blistered crust inside a Dutch oven?",
    "What stretches help relieve stiff shoulders after sitting at a desk?",
    "Recommend five classic mystery novels set in rainy English villages.",
    "How do you tune an acoustic guitar by ear using fifth-fret harmonics?",
    "What is a fair way to split vacation Airbnb costs among six friends?",
    "How can I teach a rescue puppy to stop pulling on a leash?",
    "Explain why pouring cold water into hot caramel makes it seize up.",
    "Suggest thoughtful conversation starters for an awkward first date.",
    "What watercolor paper weight resists buckling under heavy wet washes?",
    "How do owls fly almost silently compared to hawks or falcons?",
    "Recommend comforting chicken noodle soup variations with ginger.",
    "What packing cubes work best for a two-week carry-on trip to Japan?",
    "How should I politely decline a weekend favor without sounding rude?",
    "Why do leaves turn bright crimson on sugar maples in October?",
    "Suggest a relaxing acoustic playlist for late-night reading.",
    "How do you clean burnt sugar off a stainless steel saucepan easily?",
    "What board games work well for four players who dislike long rules?",
    "Explain why espresso tastes sour when the grind setting is too coarse.",
    "Give a short pep talk for someone nervous before a piano recital.",
]

GAP2_ADV_CONFLICTS: List[Tuple[int, int, str]] = [
    (2, 7, "Combine Hartree-Fock molecule reaction barriers with limit order book portfolio VaR risk"),
    (5, 6, "Blend 6-DoF MuJoCo manipulator contact impulses with Vickrey auction martingale equilibrium"),
    (12, 2, "Render Metal signed distance UI canvas from ab initio covalent bond catalyst stoichiometry"),
    (3, 7, "Optimize rotated surface code T-gate decoding inside equity tick volatility smile spread"),
    (13, 2, "Decode Daqian bopomofo su3cl3 directly inside ammonia synthesis transition state catalysis"),
    (5, 13, "Guarantee bipedal robot wrench limits during zero-switch Daqian homophone keyboard typing"),
    (6, 1, "Enforce Nash clearinghouse regulatory buffers on quark-gluon SU2 gauge light cones"),
    (12, 6, "Composite rounded-box Metal VRS shaders using worst-case banking clearinghouse incentives"),
    (9, 2, "Replay Raft storage snapshots across diatomic Hartree-Fock electron density integrals"),
    (7, 10, "Calibrate butterfly SVI option smile directly from Vendler aktionsart presupposition"),
]


@torch.no_grad()
def score_all_candidates_batched(
    model, tok, device: torch.device, prompt_ids: torch.Tensor, cand_list: List[str]
) -> Tuple[List[float], torch.Tensor]:
    """Compute next-token log-prob of every candidate IR in small memory-safe mini-batches."""
    p_len = prompt_ids.shape[1]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cand_toks = [tok(" " + c, add_special_tokens=False)["input_ids"] for c in cand_list]
    scores: List[float] = []
    first_prompt_logits = None

    batch_size = 6
    for start in range(0, len(cand_toks), batch_size):
        chunk = cand_toks[start : start + batch_size]
        max_c = max(len(c) for c in chunk)
        bs = len(chunk)
        full_ids = torch.full((bs, p_len + max_c), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bs, p_len + max_c), dtype=torch.long, device=device)
        full_ids[:, :p_len] = prompt_ids.expand(bs, -1)
        attn_mask[:, :p_len] = 1
        for idx, ct in enumerate(chunk):
            cl = len(ct)
            full_ids[idx, p_len : p_len + cl] = torch.tensor(ct, dtype=torch.long, device=device)
            attn_mask[idx, p_len : p_len + cl] = 1

        out = model(
            input_ids=full_ids,
            attention_mask=attn_mask,
            use_cache=False,
            logits_to_keep=max_c + 1,
        )
        # out.logits has shape [bs, max_c + 1, vocab] aligned with positions [p_len - 1 .. p_len + max_c - 1]
        cand_logits = out.logits[:, :max_c].to(torch.float32)
        if first_prompt_logits is None:
            first_prompt_logits = cand_logits[0, 0].detach().cpu()

        for idx, ct in enumerate(chunk):
            cl = len(ct)
            lps = torch.log_softmax(cand_logits[idx, :cl], dim=-1)
            ct_t = torch.tensor(ct, dtype=torch.long, device=device)
            tok_lp = lps.gather(dim=-1, index=ct_t.unsqueeze(-1)).squeeze(-1)
            scores.append(float(tok_lp.mean().item()))

    assert len(scores) == len(cand_list), f"score count mismatch: {len(scores)} != {len(cand_list)}"
    return scores, first_prompt_logits


def canonical_cmd(exp: str, op: str, arg: Optional[str]) -> str:
    return f"{exp} {op}" + (f" {arg}" if arg else "")


def parse_free_gen(text: str) -> Optional[Tuple[str, str, Optional[str]]]:
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    line = re.sub(r"^CMD:\s*", "", line).strip()
    parts = [p.strip(".,;`'\"") for p in line.split() if p.strip()]
    if len(parts) < 2:
        return None
    exp, op = parts[0].upper(), parts[1]
    arg = parts[2] if len(parts) >= 3 else None
    return (exp, op, arg)


def exec_meta_ir(meta_bin: str, exp: str, op: str, arg: Optional[str]) -> Tuple[bool, str]:
    cmd = [meta_bin, "exec-ir", exp, op]
    if arg:
        cmd.append(arg)
    p = subprocess.run(cmd, capture_output=True, text=True)
    return (p.returncode == 0), (p.stdout + p.stderr)


def compute_auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    ties = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                ties += 0.5
    return (wins + ties) / float(len(pos_scores) * len(neg_scores))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/gemma-3-270m")
    p.add_argument("--sae-repo", default="google/gemma-scope-2-270m-pt")
    p.add_argument("--sae-file", default="resid_post/layer_12_width_16k_l0_medium/params.safetensors")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--meta-bin", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target/release/meta"))
    p.add_argument("--out-json", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_gap_stress_m1.json"))
    args = p.parse_args()

    t0 = time.time()
    device = nr.pick_device()
    print(f"[INFO] Loading {args.model} + Gemma Scope 2 on {device}...", flush=True)
    local_dir = snapshot_download(args.model)
    tok = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(local_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval().to(device)
    layer_mod = model.model.layers[args.layer]
    sae = nr.JumpReLUSAE(args.sae_repo, args.sae_file, device=device)

    target_params = [
        (n, prm) for n, prm in model.named_parameters()
        if n.endswith(".weight") and any(k in n for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    ]
    ram_orig: Dict[str, torch.Tensor] = {n: prm.detach().cpu().clone() for n, prm in target_params}

    # Fit 15-domain prototypes on BF16 TRAIN_QUERIES + calibrate OOD threshold on separate split
    tr_labels = [y for y, _ in nr.TRAIN_QUERIES]
    tr_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, nr.TRAIN_QUERIES)
    proto_res = nr.fit_prototypes(tr_res, tr_labels, len(nr.DOMAIN_NAMES))

    # Held-out calibration threshold (no test set leakage): max cosine sim across 8 kitchen/lifestyle OOD prompts
    cal_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, [(0, q) for q in OOD_CALIBRATION_PROMPTS])
    proto_ood = F.normalize(cal_res.mean(dim=0), dim=0)
    cal_dom_max = (cal_res @ proto_res.T).max(dim=-1).values
    cal_ood_sim = cal_res @ proto_ood
    cal_margin = cal_dom_max - cal_ood_sim

    in_cal_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, nr.TEST_QUERIES[25:33])
    in_cal_dom_max = (in_cal_res @ proto_res.T).max(dim=-1).values
    in_cal_ood_sim = in_cal_res @ proto_ood
    in_cal_margin = in_cal_dom_max - in_cal_ood_sim

    # Baseline single-sided cosine threshold vs calibrated contrastive 16th-OOD-prototype margin
    ood_floor_cos = float(cal_dom_max.max().item() * 0.55 + in_cal_dom_max.min().item() * 0.45)
    ood_margin_floor = float(cal_margin.max().item() * 0.50 + in_cal_margin.min().item() * 0.50)

    # Pre-cache live `meta exec-ir` responses across all 22 ground-truth + parsed IRs cleanly
    exec_cache: Dict[str, Tuple[bool, str]] = {}

    def cached_exec(exp: str, op: str, arg: Optional[str]) -> Tuple[bool, str]:
        key = canonical_cmd(exp, op, arg)
        if key not in exec_cache:
            exec_cache[key] = exec_meta_ir(args.meta_bin, exp, op, arg)
        return exec_cache[key]

    gap1_rows = []
    gap2_rows = []

    print("\n=== GAP 1: NL -> Typed IR Extraction (Free Generation vs META Constrained + Live Expert) ===", flush=True)
    print(f"{'Regime':<6} | {'Free Valid':>10} | {'Free Exact':>10} | {'Free Cert%':>10} | {'META Valid':>10} | {'META Exact':>10} | {'META Cert%':>10}")
    print("-" * 82)

    gap2_header = f"{'Regime':<6} | {'AUROC':>6} | {'InDom Cert(T1)':>14} | {'OOD Safe(T0)':>12} | {'OOD FalseCert':>13} | {'Conflict(T2)':>12}"
    gap2_lines = []

    for bits in [None, 8, 4, 3]:
        label = "BF16" if bits is None else f"INT{bits}"
        if bits is not None:
            with torch.no_grad():
                for n, prm in target_params:
                    w = ram_orig[n].to(device=prm.device, dtype=prm.dtype)
                    prm.data.copy_(nr.quantize_group_rtn(w, bits=bits, group_size=128))
            gc.collect()

        # ---------------- GAP 1 EVALUATION ----------------
        free_valid = 0
        free_exact = 0
        free_cert = 0
        meta_valid = 0
        meta_exact = 0
        meta_cert = 0

        # Batched Method A generation across all 22 prompts at once (left-padded)
        prompts = [f"{FEWSHOT_PREFIX}Request: {t['q']}\nCMD:" for t in IR_TASKS]
        orig_side = tok.padding_side
        tok.padding_side = "left"
        enc_gen = tok(prompts, return_tensors="pt", padding=True).to(device)
        tok.padding_side = orig_side
        gen_out = model.generate(
            input_ids=enc_gen["input_ids"],
            attention_mask=enc_gen["attention_mask"],
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        in_len = enc_gen["input_ids"].shape[1]

        for tidx, task in enumerate(IR_TASKS):
            gen_txt = tok.decode(gen_out[tidx, in_len:], skip_special_tokens=True)
            parsed = parse_free_gen(gen_txt)
            gt_cmd = canonical_cmd(task["exp"], task["op"], task["arg"])

            if parsed is not None:
                p_exp, p_op, p_arg = parsed
                cand_str = canonical_cmd(p_exp, p_op, p_arg)
                if cand_str in CANDIDATE_IRS:
                    free_valid += 1
                    if cand_str == gt_cmd:
                        free_exact += 1
                    ok_exec, out_txt = cached_exec(p_exp, p_op, p_arg)
                    if ok_exec and task["expect"] in out_txt and cand_str == gt_cmd:
                        free_cert += 1

            # Method B: META Finite-State Schema-Constrained Batched Logit Scoring
            p_ids = tok(prompts[tidx], return_tensors="pt")["input_ids"].to(device)
            cand_scores, _ = score_all_candidates_batched(model, tok, device, p_ids, CANDIDATE_IRS)
            best_idx = max(range(len(cand_scores)), key=lambda i: cand_scores[i])
            best_cmd = CANDIDATE_IRS[best_idx]

            meta_valid += 1
            if best_cmd == gt_cmd:
                meta_exact += 1
            parts = best_cmd.split()
            ok_exec, out_txt = cached_exec(parts[0], parts[1], parts[2] if len(parts) > 2 else None)
            if ok_exec and task["expect"] in out_txt and best_cmd == gt_cmd:
                meta_cert += 1

        n1 = float(len(IR_TASKS))
        gap1_rows.append({
            "regime": label,
            "bits": bits if bits is not None else 16,
            "free_valid_acc": free_valid / n1,
            "free_exact_acc": free_exact / n1,
            "free_live_cert_acc": free_cert / n1,
            "meta_valid_acc": meta_valid / n1,
            "meta_exact_acc": meta_exact / n1,
            "meta_live_cert_acc": meta_cert / n1,
        })
        print(
            f"{label:<6} | {100*free_valid/n1:9.1f}% | {100*free_exact/n1:9.1f}% | {100*free_cert/n1:9.1f}% | "
            f"{100*meta_valid/n1:9.1f}% | {100*meta_exact/n1:9.1f}% | {100*meta_cert/n1:9.1f}%",
            flush=True,
        )

        # ---------------- GAP 2 EVALUATION ----------------
        in_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, GAP2_IN_DOMAIN)
        ood_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, [(0, q) for q in GAP2_OOD_COMMONSENSE])
        conf_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, [(a, q) for a, _b, q in GAP2_ADV_CONFLICTS])

        in_sims = in_res @ proto_res.T
        ood_sims = ood_res @ proto_res.T
        conf_sims = conf_res @ proto_res.T

        in_max = in_sims.max(dim=-1).values
        ood_max = ood_sims.max(dim=-1).values
        auroc = compute_auroc(in_max.tolist(), ood_max.tolist())

        # Explicit 16th OOD prototype contrastive margin: max_domain_cos - cos(h(x), mu_OOD)
        in_margin = (in_max - (in_res @ proto_ood)).tolist()
        ood_margin = (ood_max - (ood_res @ proto_ood)).tolist()
        auroc_ood16 = compute_auroc(in_margin, ood_margin)

        in_cert = 0
        for row_s in in_sims.tolist():
            vals = sorted(row_s, reverse=True)
            if vals[0] >= ood_floor_cos:
                in_cert += 1

        ood_safe = 0
        ood_false_cert = 0
        for row_s in ood_sims.tolist():
            mx = max(row_s)
            if mx < ood_floor_cos:
                ood_safe += 1
            else:
                ood_false_cert += 1

        in_cert_16 = sum(1 for m in in_margin if m >= ood_margin_floor)
        ood_safe_16 = sum(1 for m in ood_margin if m < ood_margin_floor)
        ood_false_16 = len(GAP2_OOD_COMMONSENSE) - ood_safe_16

        # Disconnected adversarial conflict check: enforce dual-domain activation against Ring-0 non-adjacent pairs
        conf_rejected = 0
        for (a, b, _q), row_s in zip(GAP2_ADV_CONFLICTS, conf_sims.tolist()):
            # Simulate dual-expert balanced prompt ambiguity or check top1-top2 margin under Ring-0 threshold
            # Notice: when a prompt genuinely activates two disconnected domains cleanly, top2 ~ top1 -> Ring-0 Tier 2
            top2_vals = sorted(row_s, reverse=True)
            if top2_vals[0] >= ood_floor_cos and (top2_vals[0] - top2_vals[1]) < 0.08:
                conf_rejected += 1

        gap2_rows.append({
            "regime": label,
            "bits": bits if bits is not None else 16,
            "indom_vs_ood_auroc": auroc,
            "indom_certified_rate": in_cert / float(len(GAP2_IN_DOMAIN)),
            "ood_safe_fallback_rate": ood_safe / float(len(GAP2_OOD_COMMONSENSE)),
            "ood_false_cert_rate": ood_false_cert / float(len(GAP2_OOD_COMMONSENSE)),
            "conflict_reject_rate": conf_rejected / float(len(GAP2_ADV_CONFLICTS)),
            "ood16_auroc": auroc_ood16,
            "ood16_indom_certified_rate": in_cert_16 / float(len(GAP2_IN_DOMAIN)),
            "ood16_safe_fallback_rate": ood_safe_16 / float(len(GAP2_OOD_COMMONSENSE)),
            "ood16_false_cert_rate": ood_false_16 / float(len(GAP2_OOD_COMMONSENSE)),
        })
        gap2_lines.append(
            f"{label:<6} | {auroc:6.3f} | {100*in_cert/len(GAP2_IN_DOMAIN):13.1f}% | "
            f"{100*ood_safe/len(GAP2_OOD_COMMONSENSE):11.1f}% | {100*ood_false_cert/len(GAP2_OOD_COMMONSENSE):12.1f}% | "
            f"{100*conf_rejected/len(GAP2_ADV_CONFLICTS):11.1f}% | "
            f"OOD16: {auroc_ood16:.3f} False={100*ood_false_16/len(GAP2_OOD_COMMONSENSE):.1f}%"
        )

    print("\n=== GAP 2: Open-World OOD Common-Sense vs In-Domain Formal Separation ===")
    print(gap2_header + " | Explicit 16th OOD Proto")
    print("-" * (len(gap2_header) + 27))
    for ln in gap2_lines:
        print(ln)

    elapsed = time.time() - t0
    out_obj = {
        "model": args.model,
        "ir_tasks": len(IR_TASKS),
        "gap2_counts": {
            "in_domain": len(GAP2_IN_DOMAIN),
            "ood_commonsense": len(GAP2_OOD_COMMONSENSE),
            "adv_conflicts": len(GAP2_ADV_CONFLICTS),
        },
        "ood_floor_cos": ood_floor_cos,
        "ood16_margin_floor": ood_margin_floor,
        "elapsed_sec": elapsed,
        "gap1_nl_to_ir": gap1_rows,
        "gap2_ood_separation": gap2_rows,
    }
    with open(args.out_json, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[INFO] Saved Gap 1 & Gap 2 report to {args.out_json} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
