#!/usr/bin/env python3
"""
Controlled Empirical Ablation on META Gap 1 (`benchmarks/cli_spec_ablation.py`):
Tests the software-engineering interface hypothesis on `unsloth/gemma-3-270m`:
Does exposing an explicit machine-readable Typed CLI Spec (`meta cli-spec --json`)
bridge the gap from opaque CLI syntax scoring (~13.6% BF16 / 18.2% INT4) to
reliable quantized execution across BF16, INT8, INT4, and INT3?

Compares on the exact 22 parameterized Gap 1 tasks (`IR_TASKS`):
  - Method A  (baseline from `results_gap_stress_m1.json`): Unconstrained greedy gen
  - Method B  (baseline from `results_gap_stress_m1.json`): Opaque CLI token log-prob
  - Method C0 (control): Layer-12 residual cosine over opaque CLI command strings
  - Method C1 (Spec Flat): Layer-12 residual cosine over `meta cli-spec --json`
              natural-language semantic descriptors (spec-only mean centered)
  - Method C2 (Spec Two-Stage Neural): Stage-1 Op semantic match + Stage-2
              dense cosine grounding over enum descriptions
  - Method C3 (Spec Two-Stage Structured): Stage-1 Op semantic match + Stage-2
              spec-driven canonical enum alias & typed token binding
"""

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROUTER_DIR = os.path.join(ROOT_DIR, "router")
if ROUTER_DIR not in sys.path:
    sys.path.insert(0, ROUTER_DIR)

import gap_stress_bench as gsb  # noqa: E402
import neural_router as nr  # noqa: E402


def load_cli_spec(meta_bin: str) -> Dict[str, Any]:
    p = subprocess.run([meta_bin, "cli-spec", "--json"], capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def extract_slot_for_op(
    op_spec: Dict[str, Any],
    query: str,
    q_vec_raw: Optional[torch.Tensor],
    enum_proto_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]],
    excluded_enums: set,
    structured_enum: bool = False,
) -> Optional[str]:
    args_spec = op_spec.get("args", [])
    req_args = [a for a in args_spec if a.get("required", False)]
    if not req_args:
        return None
    a0 = req_args[0]
    kind = a0["kind"]
    if kind == "enum":
        op_id = op_spec["id"]
        mu_e, mat_e, raw_e, vals_e = enum_proto_bank[op_id]
        if structured_enum:
            ql = query.lower()
            best_score = (0, 0)
            best_val: Optional[str] = None
            for ev in a0["values"]:
                candidates = [ev["value"]] + list(ev.get("aliases", []))
                matched_lens: List[int] = []
                for al in candidates:
                    pat = r"(?<![a-z0-9_])" + re.escape(al.lower()) + r"(?![a-z0-9_])"
                    if re.search(pat, ql):
                        matched_lens.append(len(al))
                if matched_lens:
                    score = (len(set(matched_lens)), max(matched_lens))
                    if score > best_score:
                        best_score = score
                        best_val = ev["value"]
            if best_val is not None:
                return best_val
            assert q_vec_raw is not None
            sims_raw = q_vec_raw @ raw_e.T
            return vals_e[int(torch.argmax(sims_raw).item())]
        assert q_vec_raw is not None
        qc = F.normalize(q_vec_raw - mu_e, dim=0)
        sims = qc @ mat_e.T
        best_i = int(torch.argmax(sims).item())
        return vals_e[best_i]
    if kind == "literal_token":
        pat = re.compile(a0.get("pattern") or r"^[a-z0-9,./;-]{4,}$")
        for raw_tok in query.split():
            cleaned = raw_tok.strip(".,!?;:'\"()[]{}")
            if (
                cleaned
                and cleaned not in excluded_enums
                and pat.match(cleaned)
                and any(c.isdigit() or c in ",./;-" for c in cleaned)
            ):
                return cleaned
        return None
    if kind == "integer":
        m = re.search(r"\b([0-9]+)\b", query)
        return m.group(1) if m else None
    return None


@torch.no_grad()
def extract_raw_resids(model, tok, layer_mod, device: torch.device, texts: List[str]) -> torch.Tensor:
    """Capture Layer-12 residual vectors `(last_tok + mean_tok) * 0.5` matching `neural_router.py`."""
    captured: List[torch.Tensor] = []

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        last_tok = h[:, -1, :].to(torch.float32)
        mean_tok = h.to(torch.float32).mean(dim=1)
        captured.append((last_tok + mean_tok) * 0.5)

    h_handle = layer_mod.register_forward_hook(hook)
    vecs: List[torch.Tensor] = []
    try:
        for txt in texts:
            captured.clear()
            enc = tok(txt, return_tensors="pt")
            _ = model(input_ids=enc["input_ids"].to(device), use_cache=False)
            vecs.append(F.normalize(captured[0][0], dim=0).cpu())
    finally:
        h_handle.remove()
    return torch.stack(vecs, dim=0)


def build_candidates_from_spec(spec: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], set]:
    """Build flat candidate catalog and per-op catalog strictly from `meta cli-spec --json`."""
    flat_items: List[Dict[str, Any]] = []
    ops = spec["operations"]
    excluded_enums = set()

    for op in ops:
        req_args = [a for a in op.get("args", []) if a.get("required", False)]
        if req_args and req_args[0]["kind"] == "enum":
            a0 = req_args[0]
            for ev in a0["values"]:
                excluded_enums.add(ev["value"])
                flat_items.append(
                    {
                        "exp": op["expert"],
                        "op": op["op"],
                        "arg": ev["value"],
                        "needs_slot": False,
                        "op_spec": op,
                        "opaque_text": f"{op['expert']} {op['op']} {ev['value']}",
                        "spec_text": (
                            f"{op['expert']} {op['op']}: {op['summary']} "
                            f"{op['domain_semantics']} Parameter {a0['name']} ({ev['value']}): {ev['description']}"
                        ),
                    }
                )
        elif req_args and req_args[0]["kind"] == "literal_token":
            a0 = req_args[0]
            flat_items.append(
                {
                    "exp": op["expert"],
                    "op": op["op"],
                    "arg": None,
                    "needs_slot": True,
                    "op_spec": op,
                    "opaque_text": f"{op['expert']} {op['op']}",
                    "spec_text": (
                        f"{op['expert']} {op['op']}: {op['summary']} "
                        f"{op['domain_semantics']} Input {a0['name']}: {a0['description']}"
                    ),
                }
            )
        elif req_args and req_args[0]["kind"] == "integer":
            a0 = req_args[0]
            flat_items.append(
                {
                    "exp": op["expert"],
                    "op": op["op"],
                    "arg": None,
                    "needs_slot": True,
                    "op_spec": op,
                    "opaque_text": f"{op['expert']} {op['op']}",
                    "spec_text": f"{op['expert']} {op['op']}: {op['summary']} {op['domain_semantics']} Input {a0['name']}: {a0['description']}",
                }
            )
        else:
            flat_items.append(
                {
                    "exp": op["expert"],
                    "op": op["op"],
                    "arg": None,
                    "needs_slot": False,
                    "op_spec": op,
                    "opaque_text": f"{op['expert']} {op['op']}",
                    "spec_text": f"{op['expert']} {op['op']}: {op['summary']} {op['domain_semantics']}",
                }
            )
    return flat_items, ops, excluded_enums


def evaluate_selection(
    cand_cmds: List[Tuple[str, str, Optional[str]]],
    tasks: List[dict],
    exec_cache: Dict[str, Tuple[bool, str]],
    meta_bin: str,
) -> Dict[str, Any]:
    valid = 0
    exact = 0
    cert = 0
    misses: List[Dict[str, str]] = []
    for (p_exp, p_op, p_arg), task in zip(cand_cmds, tasks):
        gt_cmd = gsb.canonical_cmd(task["exp"], task["op"], task["arg"])
        pred_cmd = gsb.canonical_cmd(p_exp, p_op, p_arg)
        if p_exp and p_op:
            valid += 1
        if pred_cmd == gt_cmd:
            exact += 1
        key = pred_cmd
        if key not in exec_cache:
            exec_cache[key] = gsb.exec_meta_ir(meta_bin, p_exp, p_op, p_arg)
        ok_exec, out_txt = exec_cache[key]
        if ok_exec and task["expect"] in out_txt and pred_cmd == gt_cmd:
            cert += 1
        else:
            misses.append({"id": task["id"], "gt": gt_cmd, "pred": pred_cmd})
    n = float(len(tasks))
    return {
        "valid_acc": valid / n,
        "exact_acc": exact / n,
        "live_cert_acc": cert / n,
        "exact_count": exact,
        "live_cert_count": cert,
        "misses": misses,
    }


def center_norm(vecs: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return F.normalize(vecs - mu.unsqueeze(0), dim=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/gemma-3-270m")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--meta-bin", default=os.path.join(ROOT_DIR, "target/release/meta"))
    p.add_argument("--baseline-json", default=os.path.join(ROUTER_DIR, "results_gap_stress_m1.json"))
    p.add_argument("--out-json", default=os.path.join(ROUTER_DIR, "results_cli_spec_ablation_m1.json"))
    args = p.parse_args()

    t0 = time.time()
    cli_spec = load_cli_spec(args.meta_bin)
    flat_items, op_specs, excluded_enums = build_candidates_from_spec(cli_spec)
    print(
        f"[INFO] Loaded schema={cli_spec['schema_version']} ({len(op_specs)} ops, {len(flat_items)} flat spec entries)",
        flush=True,
    )

    baseline_map: Dict[str, dict] = {}
    if os.path.isfile(args.baseline_json):
        with open(args.baseline_json) as f:
            bdata = json.load(f)
            for row in bdata.get("gap1_nl_to_ir", []):
                baseline_map[row["regime"]] = row

    device = nr.pick_device()
    local_dir = snapshot_download(args.model)
    tok = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(local_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval().to(device)
    layer_mod = model.model.layers[args.layer]

    target_params = [
        (n, prm)
        for n, prm in model.named_parameters()
        if n.endswith(".weight")
        and any(k in n for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    ]
    ram_orig: Dict[str, torch.Tensor] = {n: prm.detach().cpu().clone() for n, prm in target_params}

    # Index the Standard CLI Spec ONCE at BF16 (strictly decoupled from IR_TASKS queries!)
    c0_texts = [it["opaque_text"] for it in flat_items]
    c1_texts = [it["spec_text"] for it in flat_items]
    c2_op_texts = [f"{op['expert']} {op['op']}: {op['summary']} {op['domain_semantics']}" for op in op_specs]

    c0_raw = extract_raw_resids(model, tok, layer_mod, device, c0_texts)
    c1_raw = extract_raw_resids(model, tok, layer_mod, device, c1_texts)
    c2_op_raw = extract_raw_resids(model, tok, layer_mod, device, c2_op_texts)

    mu_c0 = c0_raw.mean(dim=0)
    mu_c1 = c1_raw.mean(dim=0)
    mu_c2_op = c2_op_raw.mean(dim=0)

    c0_norm_c = center_norm(c0_raw, mu_c0)
    c1_norm_c = center_norm(c1_raw, mu_c1)
    c2_op_norm_c = center_norm(c2_op_raw, mu_c2_op)

    # Pre-index enum argument spaces per op for C2/C3 Stage-2 slot grounding
    enum_proto_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]] = {}
    for op in op_specs:
        req_args = [a for a in op.get("args", []) if a.get("required", False)]
        if req_args and req_args[0]["kind"] == "enum":
            vals = req_args[0]["values"]
            e_texts = [f"{ev['value']}: {ev['description']}" for ev in vals]
            e_raw = extract_raw_resids(model, tok, layer_mod, device, e_texts)
            mu_e = e_raw.mean(dim=0)
            enum_proto_bank[op["id"]] = (mu_e, center_norm(e_raw, mu_e), e_raw, [ev["value"] for ev in vals])

    task_queries = [t["q"] for t in gsb.IR_TASKS]
    exec_cache: Dict[str, Tuple[bool, str]] = {}
    rows: List[Dict[str, Any]] = []

    print("\n=== Gap 1 Controlled CLI Spec Ablation (`gemma-3-270m`, 22 Live-Verified IR Tasks) ===")
    print(
        f"{'Regime':<6} | {'A:Free':>7} | {'B:LogP':>7} | {'C0:OpqEmb':>9} | "
        f"{'C1:SpecCtr':>10} | {'C2:OpAcc':>8} | {'C2:NeuralSlot':>13} | {'C3:SchemaSlot':>13}"
    )
    print("-" * 96)

    for bits in [None, 8, 4, 3]:
        label = "BF16" if bits is None else f"INT{bits}"
        if bits is not None:
            with torch.no_grad():
                for n, prm in target_params:
                    w = ram_orig[n].to(device=prm.device, dtype=prm.dtype)
                    prm.data.copy_(nr.quantize_group_rtn(w, bits=bits, group_size=128))
            gc.collect()

        q_raw = extract_raw_resids(model, tok, layer_mod, device, task_queries)

        # C0: Opaque CLI string embedding (centered on opaque spec mean)
        q_c0 = center_norm(q_raw, mu_c0)
        sims_c0 = q_c0 @ c0_norm_c.T
        preds_c0: List[Tuple[str, str, Optional[str]]] = []
        for idx, best_i in enumerate(torch.argmax(sims_c0, dim=-1).tolist()):
            it = flat_items[best_i]
            arg = (
                extract_slot_for_op(it["op_spec"], task_queries[idx], q_raw[idx], enum_proto_bank, excluded_enums)
                if it["needs_slot"]
                else it["arg"]
            )
            preds_c0.append((it["exp"], it["op"], arg))
        res_c0 = evaluate_selection(preds_c0, gsb.IR_TASKS, exec_cache, args.meta_bin)

        # C1 raw (uncentered cosine over explicit spec descriptors)
        sims_c1_raw = q_raw @ c1_raw.T
        preds_c1_raw: List[Tuple[str, str, Optional[str]]] = []
        for idx, best_i in enumerate(torch.argmax(sims_c1_raw, dim=-1).tolist()):
            it = flat_items[best_i]
            arg = (
                extract_slot_for_op(it["op_spec"], task_queries[idx], q_raw[idx], enum_proto_bank, excluded_enums)
                if it["needs_slot"]
                else it["arg"]
            )
            preds_c1_raw.append((it["exp"], it["op"], arg))
        res_c1_raw = evaluate_selection(preds_c1_raw, gsb.IR_TASKS, exec_cache, args.meta_bin)

        # C1 centered (spec-only mean centered cosine over explicit spec descriptors)
        q_c1 = center_norm(q_raw, mu_c1)
        sims_c1_ctr = q_c1 @ c1_norm_c.T
        preds_c1_ctr: List[Tuple[str, str, Optional[str]]] = []
        for idx, best_i in enumerate(torch.argmax(sims_c1_ctr, dim=-1).tolist()):
            it = flat_items[best_i]
            arg = (
                extract_slot_for_op(it["op_spec"], task_queries[idx], q_raw[idx], enum_proto_bank, excluded_enums)
                if it["needs_slot"]
                else it["arg"]
            )
            preds_c1_ctr.append((it["exp"], it["op"], arg))
        res_c1_ctr = evaluate_selection(preds_c1_ctr, gsb.IR_TASKS, exec_cache, args.meta_bin)

        # C2 / C3 Two-Stage Typed Spec Interface: Stage 1 Op match -> Stage 2 Neural (C2) vs Schema Alias (C3)
        q_c2_op = center_norm(q_raw, mu_c2_op)
        sims_c2_op = q_c2_op @ c2_op_norm_c.T
        op_ok = 0
        preds_c2: List[Tuple[str, str, Optional[str]]] = []
        preds_c3: List[Tuple[str, str, Optional[str]]] = []
        for idx, op_idx in enumerate(torch.argmax(sims_c2_op, dim=-1).tolist()):
            op_spec = op_specs[op_idx]
            task = gsb.IR_TASKS[idx]
            if op_spec["expert"] == task["exp"] and op_spec["op"] == task["op"]:
                op_ok += 1
            arg_c2 = extract_slot_for_op(
                op_spec, task_queries[idx], q_raw[idx], enum_proto_bank, excluded_enums, structured_enum=False
            )
            arg_c3 = extract_slot_for_op(
                op_spec, task_queries[idx], q_raw[idx], enum_proto_bank, excluded_enums, structured_enum=True
            )
            preds_c2.append((op_spec["expert"], op_spec["op"], arg_c2))
            preds_c3.append((op_spec["expert"], op_spec["op"], arg_c3))
        res_c2 = evaluate_selection(preds_c2, gsb.IR_TASKS, exec_cache, args.meta_bin)
        res_c3 = evaluate_selection(preds_c3, gsb.IR_TASKS, exec_cache, args.meta_bin)
        op_acc = op_ok / float(len(gsb.IR_TASKS))

        b_row = baseline_map.get(label, {})
        free_cert = b_row.get("free_live_cert_acc", 0.0)
        logp_cert = b_row.get("meta_live_cert_acc", 0.0)

        rows.append(
            {
                "regime": label,
                "bits": bits if bits is not None else 16,
                "baseline_free_cert_acc": free_cert,
                "baseline_opaque_logp_cert_acc": logp_cert,
                "c0_opaque_embed_cert_acc": res_c0["live_cert_acc"],
                "c0_opaque_embed_exact_acc": res_c0["exact_acc"],
                "c1_spec_raw_cert_acc": res_c1_raw["live_cert_acc"],
                "c1_spec_centered_cert_acc": res_c1_ctr["live_cert_acc"],
                "c1_spec_centered_exact_acc": res_c1_ctr["exact_acc"],
                "c2_stage1_op_acc": op_acc,
                "c2_typed_spec_cert_acc": res_c2["live_cert_acc"],
                "c2_typed_spec_exact_acc": res_c2["exact_acc"],
                "c3_structured_spec_cert_acc": res_c3["live_cert_acc"],
                "c3_structured_spec_exact_acc": res_c3["exact_acc"],
                "c1_misses": res_c1_ctr["misses"] if label in ("BF16", "INT4") else [],
                "c2_misses": res_c2["misses"] if label in ("BF16", "INT4") else [],
                "c3_misses": res_c3["misses"] if label in ("BF16", "INT4") else [],
            }
        )
        print(
            f"{label:<6} | {100*free_cert:6.1f}% | {100*logp_cert:6.1f}% | {100*res_c0['live_cert_acc']:8.1f}% | "
            f"{100*res_c1_ctr['live_cert_acc']:9.1f}% | {100*op_acc:7.1f}% | "
            f"{100*res_c2['live_cert_acc']:12.1f}% | {100*res_c3['live_cert_acc']:12.1f}%",
            flush=True,
        )

    elapsed = time.time() - t0
    out_obj = {
        "schema_version": cli_spec["schema_version"],
        "model": args.model,
        "ir_tasks": len(gsb.IR_TASKS),
        "spec_ops": len(op_specs),
        "spec_flat_entries": len(flat_items),
        "elapsed_sec": elapsed,
        "ablation": rows,
    }
    with open(args.out_json, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[INFO] Saved CLI Spec ablation to {args.out_json} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
