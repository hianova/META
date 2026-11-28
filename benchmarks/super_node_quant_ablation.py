#!/usr/bin/env python3
"""
Controlled Reverse Water-Filling / Super-Node Mixed-Precision Ablation (`benchmarks/super_node_quant_ablation.py`):
Tests whether the INT3 performance cliff in `unsloth/gemma-3-270m` across all three
META benchmarks (`15-Domain Routing`, `Gap 1 C3 SchemaSlot`, `Gap 2 OOD16 AUROC`) is
caused by Uniform Fixed-INT truncation corrupting ~0.1%-2% heavy-tailed Super-Nodes
and their shared group quantization scales.

Zero Test-Set Leakage:
  - Input-channel saliency (act_rms * weight_rms) is calibrated strictly on `TRAIN_QUERIES`.
  - All 15-domain prototypes, OOD16 prototypes, and `meta.cli.spec.v1` descriptors are
    indexed once in BF16 before quantization.
"""

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROUTER_DIR = os.path.join(ROOT_DIR, "router")
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
for p in (ROUTER_DIR, BENCH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import cli_spec_ablation as csa  # noqa: E402
import gap_stress_bench as gsb  # noqa: E402
import neural_router as nr  # noqa: E402

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@torch.no_grad()
def calibrate_input_rms(model, tok, device: torch.device, texts: List[str]) -> Dict[str, torch.Tensor]:
    """Measure per-input-channel activation RMS across target linear modules on TRAIN_QUERIES only."""
    sum_sq: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []

    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod_name.split(".")[-1] in TARGET_SUFFIXES:
            param_key = f"{mod_name}.weight"

            def make_hook(pkey: str):
                def hook(_m, inp):
                    x = inp[0].detach().to(torch.float32)
                    x_flat = x.reshape(-1, x.shape[-1])
                    sq = x_flat.pow(2).sum(dim=0).cpu()
                    if pkey not in sum_sq:
                        sum_sq[pkey] = sq
                        counts[pkey] = int(x_flat.shape[0])
                    else:
                        sum_sq[pkey] += sq
                        counts[pkey] += int(x_flat.shape[0])

                return hook

            handles.append(mod.register_forward_pre_hook(make_hook(param_key)))

    try:
        for txt in texts:
            enc = tok(txt, return_tensors="pt")
            _ = model(input_ids=enc["input_ids"].to(device), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {k: torch.sqrt((sum_sq[k] / float(max(counts[k], 1))).clamp(min=1e-12)) for k in sum_sq}


def quantize_super_node(
    w_cpu: torch.Tensor,
    bits: int,
    group_size: int = 128,
    ch_saliency: Optional[torch.Tensor] = None,
    ch_frac: float = 0.0,
    wt_frac: float = 0.0,
) -> Tuple[torch.Tensor, float]:
    """
    Mixed-precision RTN quantizer isolating salient Super-Channels / elementwise outliers
    in BF16 before computing group-128 amax scales on ordinary weights.
    """
    orig_dtype = w_cpu.dtype
    wf = w_cpu.to(torch.float32)
    out_dim, in_dim = wf.shape
    protect_mask = torch.zeros_like(wf, dtype=torch.bool)

    k_ch = 0
    if ch_frac > 0.0 and ch_saliency is not None:
        k_ch = max(1, int(round(ch_frac * float(in_dim))))
        k_ch = min(k_ch, in_dim)
        top_cols = torch.topk(ch_saliency, k=k_ch, largest=True).indices
        protect_mask[:, top_cols] = True

    unprot = wf.masked_fill(protect_mask, 0.0)
    k_wt = 0
    if wt_frac > 0.0:
        k_wt = max(1, int(round(wt_frac * float(wf.numel()))))
        top_w = torch.topk(unprot.abs().reshape(-1), k=k_wt, largest=True).indices
        protect_mask.reshape(-1)[top_w] = True
        unprot = wf.masked_fill(protect_mask, 0.0)

    flat = unprot.reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
    groups = flat.view(-1, group_size)
    qmax = float((1 << (bits - 1)) - 1)
    scale = (groups.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
    q = torch.clamp(torch.round(groups / scale), -qmax, qmax)
    wq = (q * scale).reshape(-1)[: wf.numel()].view(out_dim, in_dim)
    w_mixed = torch.where(protect_mask, wf, wq).to(orig_dtype)

    n_elems = float(wf.numel())
    n_ch_elems = float(k_ch * out_dim)
    # Honest bit accounting: ordinary weight bits + FP16 group-128 scale (0.125 bpp)
    # + BF16 super-channels + 32b (16b value + 16b CSR col index) per elementwise outlier
    actual_wt_frac = float(k_wt) / n_elems
    actual_ch_frac = n_ch_elems / n_elems
    eff_bpp = (
        (1.0 - actual_ch_frac - actual_wt_frac) * float(bits)
        + (float(groups.shape[0]) * 16.0) / n_elems
        + actual_ch_frac * 16.0
        + actual_wt_frac * 32.0
    )
    return w_mixed, eff_bpp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/gemma-3-270m")
    p.add_argument("--sae-repo", default="google/gemma-scope-2-270m-pt")
    p.add_argument("--sae-file", default="resid_post/layer_12_width_16k_l0_medium/params.safetensors")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--meta-bin", default=os.path.join(ROOT_DIR, "target/release/meta"))
    p.add_argument("--out-json", default=os.path.join(ROUTER_DIR, "results_super_node_ablation_m1.json"))
    args = p.parse_args()

    t0 = time.time()
    device = nr.pick_device()
    local_dir = snapshot_download(args.model)
    tok = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(local_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval().to(device)
    layer_mod = model.model.layers[args.layer]
    sae = nr.JumpReLUSAE(args.sae_repo, args.sae_file, device=device)

    target_params = [
        (n, prm) for n, prm in model.named_parameters() if n.endswith(".weight") and n.split(".")[-2] in TARGET_SUFFIXES
    ]
    ram_orig: Dict[str, torch.Tensor] = {n: prm.detach().cpu().clone() for n, prm in target_params}

    # 1. Calibrate per-channel saliency strictly on TRAIN_QUERIES (45 prompts)
    train_texts = [q for _y, q in nr.TRAIN_QUERIES]
    act_rms = calibrate_input_rms(model, tok, device, train_texts)
    saliency: Dict[str, torch.Tensor] = {}
    for n, w_cpu in ram_orig.items():
        w_rms = w_cpu.to(torch.float32).pow(2).mean(dim=0).sqrt()
        saliency[n] = act_rms[n] * w_rms

    # 2. Index static BF16 references (15D prototypes, OOD16 prototype + margin floor, CLI Spec Ops)
    tr_labels = [y for y, _ in nr.TRAIN_QUERIES]
    te_labels = [y for y, _ in nr.TEST_QUERIES]
    tr_res, tr_sae = nr.extract_features(model, tok, layer_mod, sae, device, nr.TRAIN_QUERIES)
    proto_res = nr.fit_prototypes(tr_res, tr_labels, len(nr.DOMAIN_NAMES))
    proto_sae = nr.fit_prototypes(tr_sae, tr_labels, len(nr.DOMAIN_NAMES))

    cal_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, [(0, q) for q in gsb.OOD_CALIBRATION_PROMPTS])
    proto_ood = F.normalize(cal_res.mean(dim=0), dim=0)
    cal_margin = (cal_res @ proto_res.T).max(dim=-1).values - (cal_res @ proto_ood)

    in_cal_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, nr.TEST_QUERIES[25:33])
    in_cal_margin = (in_cal_res @ proto_res.T).max(dim=-1).values - (in_cal_res @ proto_ood)
    ood_margin_floor = float(cal_margin.max().item() * 0.50 + in_cal_margin.min().item() * 0.50)

    cli_spec = csa.load_cli_spec(args.meta_bin)
    flat_items, op_specs, excluded_enums = csa.build_candidates_from_spec(cli_spec)
    c2_op_texts = [f"{op['expert']} {op['op']}: {op['summary']} {op['domain_semantics']}" for op in op_specs]
    c2_op_raw = csa.extract_raw_resids(model, tok, layer_mod, device, c2_op_texts)
    mu_c2_op = c2_op_raw.mean(dim=0)
    c2_op_norm_c = csa.center_norm(c2_op_raw, mu_c2_op)

    enum_proto_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]] = {}
    for op in op_specs:
        req_args = [a for a in op.get("args", []) if a.get("required", False)]
        if req_args and req_args[0]["kind"] == "enum":
            vals = req_args[0]["values"]
            e_texts = [f"{ev['value']}: {ev['description']}" for ev in vals]
            e_raw = csa.extract_raw_resids(model, tok, layer_mod, device, e_texts)
            mu_e = e_raw.mean(dim=0)
            enum_proto_bank[op["id"]] = (mu_e, csa.center_norm(e_raw, mu_e), e_raw, [ev["value"] for ev in vals])

    regimes: List[Dict[str, Any]] = [
        {"name": "BF16", "bits": None, "ch_frac": 0.0, "wt_frac": 0.0},
        {"name": "Uniform INT4", "bits": 4, "ch_frac": 0.0, "wt_frac": 0.0},
        {"name": "Uniform INT3", "bits": 3, "ch_frac": 0.0, "wt_frac": 0.0},
        {"name": "SuperNode INT3 (1% ch)", "bits": 3, "ch_frac": 0.01, "wt_frac": 0.0},
        {"name": "SuperNode INT3 (1%ch+0.1%wt)", "bits": 3, "ch_frac": 0.01, "wt_frac": 0.001},
        {"name": "Uniform INT2 (ternary)", "bits": 2, "ch_frac": 0.0, "wt_frac": 0.0},
        {"name": "SuperNode INT2 (2%ch+0.2%wt)", "bits": 2, "ch_frac": 0.02, "wt_frac": 0.002},
    ]

    exec_cache: Dict[str, Tuple[bool, str]] = {}
    task_queries = [t["q"] for t in gsb.IR_TASKS]
    results: List[Dict[str, Any]] = []

    print("\n=== Reverse Water-Filling: Super-Node Mixed-Precision vs Uniform Fixed-INT (`gemma-3-270m`) ===")
    print(
        f"{'Regime':<28} | {'Eff bpp':>7} | {'15D Top1':>8} | {'15D Top3':>8} | "
        f"{'SAE Top1':>8} | {'Gap1 C3':>7} | {'Gap2 AUC':>8} | {'FalseCert':>9}"
    )
    print("-" * 104)

    for reg in regimes:
        bits = reg["bits"]
        if bits is None:
            eff_bpp = 16.0
        else:
            bpps: List[float] = []
            tot_elems = 0
            with torch.no_grad():
                for n, prm in target_params:
                    w_q, layer_bpp = quantize_super_node(
                        ram_orig[n],
                        bits=bits,
                        group_size=128,
                        ch_saliency=saliency[n],
                        ch_frac=reg["ch_frac"],
                        wt_frac=reg["wt_frac"],
                    )
                    prm.data.copy_(w_q.to(device=prm.device, dtype=prm.dtype))
                    nel = ram_orig[n].numel()
                    bpps.append(layer_bpp * float(nel))
                    tot_elems += nel
            eff_bpp = sum(bpps) / float(tot_elems)
            gc.collect()

        # 15-Domain Eval (45 blind queries)
        te_res, te_sae = nr.extract_features(model, tok, layer_mod, sae, device, nr.TEST_QUERIES)
        res_top1, res_top3, _ = nr.eval_router(te_res, proto_res, te_labels)
        sae_top1, _, _ = nr.eval_router(te_sae, proto_sae, te_labels)

        # Gap 1 C3 Eval (22 live-verified tasks)
        q_raw = csa.extract_raw_resids(model, tok, layer_mod, device, task_queries)
        q_c2_op = csa.center_norm(q_raw, mu_c2_op)
        sims_c2 = q_c2_op @ c2_op_norm_c.T
        preds_c3: List[Tuple[str, str, Optional[str]]] = []
        for idx, op_idx in enumerate(torch.argmax(sims_c2, dim=-1).tolist()):
            op_spec = op_specs[op_idx]
            arg_c3 = csa.extract_slot_for_op(
                op_spec, task_queries[idx], q_raw[idx], enum_proto_bank, excluded_enums, structured_enum=True
            )
            preds_c3.append((op_spec["expert"], op_spec["op"], arg_c3))
        res_c3 = csa.evaluate_selection(preds_c3, gsb.IR_TASKS, exec_cache, args.meta_bin)

        # Gap 2 OOD16 Eval (25 In-Domain vs 25 OOD)
        in_res = te_res[:25]
        ood_res, _ = nr.extract_features(model, tok, layer_mod, sae, device, [(0, q) for q in gsb.GAP2_OOD_COMMONSENSE])
        in_margin = ((in_res @ proto_res.T).max(dim=-1).values - (in_res @ proto_ood)).tolist()
        ood_margin = ((ood_res @ proto_res.T).max(dim=-1).values - (ood_res @ proto_ood)).tolist()
        ood16_auroc = gsb.compute_auroc(in_margin, ood_margin)
        in_cert_16 = sum(1 for m in in_margin if m >= ood_margin_floor) / float(len(in_margin))
        ood_false_16 = sum(1 for m in ood_margin if m >= ood_margin_floor) / float(len(ood_margin))

        results.append(
            {
                "regime": reg["name"],
                "bits": bits if bits is not None else 16,
                "ch_frac": reg["ch_frac"],
                "wt_frac": reg["wt_frac"],
                "eff_bpp": eff_bpp,
                "resid_top1": res_top1,
                "resid_top3": res_top3,
                "sae_top1": sae_top1,
                "gap1_c3_cert": res_c3["live_cert_acc"],
                "gap2_ood16_auroc": ood16_auroc,
                "gap2_indom_cert": in_cert_16,
                "gap2_ood_false_cert": ood_false_16,
            }
        )
        print(
            f"{reg['name']:<28} | {eff_bpp:7.3f} | {100*res_top1:7.1f}% | {100*res_top3:7.1f}% | "
            f"{100*sae_top1:7.1f}% | {100*res_c3['live_cert_acc']:6.1f}% | {ood16_auroc:8.3f} | {100*ood_false_16:8.1f}%",
            flush=True,
        )

    elapsed = time.time() - t0
    out_obj = {
        "model": args.model,
        "schema_version": cli_spec["schema_version"],
        "calibration": "TRAIN_QUERIES_ONLY (45 prompts, zero test leakage)",
        "elapsed_sec": elapsed,
        "results": results,
    }
    with open(args.out_json, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[INFO] Saved Super-Node ablation JSON ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
