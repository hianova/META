#!/usr/bin/env python3
"""
15-Domain Typed Neuro-Symbolic MoE Router on `unsloth/gemma-3-270m` + `Gemma Scope 2`
Runs on Apple M1 (8GB) / CUDA / CPU:
  1. Fits a zero-fine-tuning 15-expert prototype router on 45 domain train queries
     using both Layer-12 residual representations and JumpReLU SAE sparse features.
  2. Evaluates 45 strictly held-out blind test queries across BF16, INT8, INT4, INT3.
  3. Streams the INT4-quantized Transformer Router logits directly into `meta bench-moe`
     to execute the 15 compiled Ring-0/C17 domain experts + LEX token firewall end-to-end.
"""

import argparse
import gc
import json
import os
import subprocess
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

DOMAIN_NAMES = [
    "MATH", "PHY", "CHEM", "QUA", "ELE",
    "ROBO", "ECON", "MKT", "INFO", "NODE",
    "SOUND", "NATURE", "BLOOM", "LEX", "TIME",
]

# 3 training prototypes per domain (45 total) — natural-language descriptions without target IDs
TRAIN_QUERIES: List[Tuple[int, str]] = [
    (0, "Compute Betti numbers and elliptic curve torsion groups for algebraic varieties."),
    (0, "Prove prime number distribution bounds in modular arithmetic lattices."),
    (0, "Analyze homology classes of compact smooth differential four-manifolds."),
    (1, "Simulate relativistic Lorentz gauge invariance on a spacetime lattice."),
    (1, "Measure scalar field soliton scattering amplitude across null cones."),
    (1, "Integrate Hamiltonian eigenstates for many-body quantum scar trajectories."),
    (2, "Calculate Hartree-Fock self-consistent field molecular orbital wavefunctions."),
    (2, "Screen covalent bond dissociation energies and reaction barriers for catalysis."),
    (2, "Predict diatomic ionization potential from ab initio electron density integrals."),
    (3, "Compile surface code stabilizer circuits to minimize physical T-gate depth."),
    (3, "Evaluate post-quantum lattice signature security under fault-tolerant noise."),
    (3, "Optimize magic state distillation scheduling inside a cryogenic quantum computer."),
    (4, "Synthesize low-power masked cryptographic hardware RTL against power leakage."),
    (4, "Check passive S-parameter frequency response across microwave transmission lines."),
    (4, "Verify electromagnetic impedance matching and PCB power delivery integrity."),
    (5, "Enforce six-degree-of-freedom robotic arm joint torque and velocity bounds."),
    (5, "Prevent bipedal walking collision impulses during rough-terrain locomotion."),
    (5, "Filter vision-language-action manipulation commands for rigid-body safety."),
    (6, "Audit multi-party auction mechanism incentives for Nash equilibrium stability."),
    (6, "Prove arbitrage-free bounds on exotic financial payoffs using martingale duals."),
    (6, "Verify institutional clearinghouse margin adequacy under regulatory stress rules."),
    (7, "Calibrate stochastic volatility implied smiles across index option expirations."),
    (7, "Measure limit order book bid-ask liquidity impact and portfolio drawdown risk."),
    (7, "Estimate variance swap replication error from intraday equity tick data."),
    (8, "Estimate universal Kolmogorov compression bounds via context tree weighting."),
    (8, "Minimize minimum description length codelengths on binary telemetry streams."),
    (8, "Compute online arithmetic coding redundancy over non-stationary byte sources."),
    (9, "Replay write-ahead transaction logs across a fault-tolerant Raft cluster."),
    (9, "Compact incremental database state deltas over deterministic UDP messaging."),
    (9, "Test distributed storage snapshots under network packet drop simulation."),
    (10, "Evaluate four-valued paraconsistent truth values for conflicting assertions."),
    (10, "Check Cech sheaf cohomology obstructions on presupposition projection graphs."),
    (10, "Detect semantic contradiction where evidence supports both truth and falsity."),
    (11, "Unify physical conservation invariants across mathematical and empirical laws."),
    (11, "Check symmetry cancellation bridges between thermodynamic and epistemic scales."),
    (11, "Verify cross-pillar universal bounds linking geometry and information theory."),
    (12, "Trace signed distance surfaces in a Metal compute shader render pass."),
    (12, "Optimize variable-rate shading triangle throughput on unified GPU memory."),
    (12, "Render anti-aliased graphical user interface primitives at sixty frames per second."),
    (13, "Decode zero-switch Taiwanese bopomofo keystrokes with homophone disambiguation."),
    (13, "Correct adjacent QWERTY finger slips via noisy-channel Viterbi search."),
    (13, "Adapt online keyboard next-key probability heatmaps during mixed code typing."),
    (14, "Detect strict-causal Jensen-Shannon topic phase shifts in streaming articles."),
    (14, "Track long-term concept consolidation scars across chronological epochs."),
    (14, "Forecast temporal emergence from disjoint actor network dipoles."),
]

# 45 strictly held-out blind test queries (3 per domain), disjoint phrasing from TRAIN_QUERIES
TEST_QUERIES: List[Tuple[int, str]] = [
    (0, "What is the Euler characteristic and Betti torsion of the torus manifold?"),
    (0, "Classify the positive definite unimodular lattice of rank eight."),
    (0, "Does elliptic curve arithmetic verify modern zero-knowledge proofs?"),
    (1, "Track quark-gluon SU2 gauge invariance inside curved Schwarzschild geometry."),
    (1, "Evaluate causal light-cone propagation in discrete classical electrodynamics."),
    (1, "Why do non-ergodic quantum many-body scars resist thermalization?"),
    (2, "Compute exact full configuration interaction energy for the hydrogen molecule."),
    (2, "Find transition states in ammonia synthesis catalysis over iron surfaces."),
    (2, "Compare basis-set superposition errors across covalent organic dimers."),
    (3, "Decode X and Z syndrome bits for a rotated distance-seven surface code."),
    (3, "How many physical qubits are required to factor RSA using Clifford+T?"),
    (3, "Benchmark ML-KEM key encapsulation latency on fault-tolerant processors."),
    (4, "Ensure passive scattering matrices obey Kalman-Yakubovich-Popov positivity."),
    (4, "Run cycle-accurate Verilator cosimulation on a masked AES S-box core."),
    (4, "Measure differential electromagnetic emission from CMOS switch transients."),
    (5, "Clamp end-effector Cartesian acceleration before hitting an obstacle."),
    (5, "Generate collision-free bipedal footstep plans inside MuJoCo physics."),
    (5, "Guarantee manipulator wrist wrench limits never exceed safety envelopes."),
    (6, "Check if a Vickrey sealed-bid procurement game remains incentive compatible."),
    (6, "Compute model-independent option upper bounds via martingale optimal transport."),
    (6, "Verify bank capital buffers satisfy worst-case clearinghouse rules."),
    (7, "Fit SVI volatility parameters without butterfly arbitrage across strikes."),
    (7, "Decompose portfolio Value-at-Risk and tail hedging under market turbulence."),
    (7, "Model high-frequency queue imbalance and adverse selection in order books."),
    (8, "How many bits per byte can adaptive PPM-D compress this binary log?"),
    (8, "Compare universal Solomonoff induction priors against Shannon entropy rates."),
    (8, "Select optimal model complexity using minimum description length criteria."),
    (9, "Recover replicated log entries after an asymmetric datacenter crash."),
    (9, "Compute incremental view updates via differential dataflow circuits."),
    (9, "Verify deterministic event ordering across peer-to-peer consensus nodes."),
    (10, "Assign Belnap knowledge states when two witnesses report opposite facts."),
    (10, "Detect Vendler aktionsart aspect clashes in temporal natural sentences."),
    (10, "Check whether local semantic interpretations glue into a global section."),
    (11, "Derive Noether conserved currents linking spacetime and logic invariance."),
    (11, "Test scaling renormalization laws unifying physical and economic equilibria."),
    (11, "Verify symmetry preservation across distinct scientific theory pillars."),
    (12, "Execute Metal GPU raymarching over implicit rounded-box scenes."),
    (12, "Reduce fragment shader bandwidth with foveated variable-rate rasterization."),
    (12, "Composite real-time translucent UI widgets directly inside Metal buffers."),
    (13, "Convert Daqian phonetic keystrokes into Chinese characters without mode switching."),
    (13, "Fix fat-finger typing errors in terminal commands like gti cmomit."),
    (13, "Disambiguate Chinese homophones using discourse fibers instead of raw frequency."),
    (14, "Identify the exact month when a scientific concept consolidated via JSD drift."),
    (14, "Avoid catastrophic forgetting of past milestones when streaming topics shift."),
    (14, "Predict concept breakthroughs strictly from prior causal citation dipoles."),
]


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class JumpReLUSAE:
    def __init__(self, repo_id: str, filename: str, device: torch.device):
        path = hf_hub_download(repo_id, filename)
        with safe_open(path, framework="pt", device="cpu") as f:
            self.w_enc = f.get_tensor("w_enc").to(device=device, dtype=torch.float32)
            self.b_enc = f.get_tensor("b_enc").to(device=device, dtype=torch.float32)
            self.threshold = f.get_tensor("threshold").to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def encode(self, resid: torch.Tensor) -> torch.Tensor:
        x = resid.to(dtype=torch.float32)
        pre = x @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold).to(dtype=torch.float32)


@torch.no_grad()
def quantize_group_rtn(w: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    orig_dtype = w.dtype
    orig_shape = w.shape
    wf = w.to(torch.float32)
    flat = wf.reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)])
    groups = flat.view(-1, group_size)
    qmax = float((1 << (bits - 1)) - 1)
    scale = (groups.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
    q = torch.clamp(torch.round(groups / scale), -qmax, qmax)
    return (q * scale).reshape(-1)[: wf.numel()].view(orig_shape).to(orig_dtype)


@torch.no_grad()
def extract_features(model, tok, layer_mod, sae: JumpReLUSAE, device: torch.device, items: List[Tuple[int, str]]):
    captured: List[torch.Tensor] = []

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        # Mean-pool sequence + emphasize last token to capture full domain intent
        last_tok = h[:, -1, :].to(torch.float32)
        mean_tok = h.to(torch.float32).mean(dim=1)
        captured.append((last_tok + mean_tok) * 0.5)

    h_handle = layer_mod.register_forward_hook(hook)
    resids = []
    saes = []
    try:
        for _lbl, text in items:
            captured.clear()
            enc = tok(text, return_tensors="pt")
            _ = model(input_ids=enc["input_ids"].to(device), use_cache=False)
            vec = captured[0][0]
            sae_vec = sae.encode(vec)
            resids.append(F.normalize(vec, dim=0).cpu())
            saes.append(F.normalize(sae_vec, dim=0).cpu())
    finally:
        h_handle.remove()
    return torch.stack(resids, dim=0), torch.stack(saes, dim=0)


def fit_prototypes(feats: torch.Tensor, labels: List[int], n_cls: int = 15) -> torch.Tensor:
    protos = []
    for c in range(n_cls):
        idx = [i for i, y in enumerate(labels) if y == c]
        proto = feats[idx].mean(dim=0)
        protos.append(F.normalize(proto, dim=0))
    return torch.stack(protos, dim=0)


def eval_router(feats: torch.Tensor, protos: torch.Tensor, labels: List[int]) -> Tuple[float, float, torch.Tensor]:
    sims = feats @ protos.T  # [N, 15]
    top3 = torch.topk(sims, k=3, dim=-1).indices.tolist()
    top1_ok = sum(1 for y, row in zip(labels, top3) if row[0] == y) / len(labels)
    top3_ok = sum(1 for y, row in zip(labels, top3) if y in row) / len(labels)
    return top1_ok, top3_ok, sims


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/gemma-3-270m")
    p.add_argument("--sae-repo", default="google/gemma-scope-2-270m-pt")
    p.add_argument("--sae-file", default="resid_post/layer_12_width_16k_l0_medium/params.safetensors")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--meta-bin", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "target/release/meta"))
    p.add_argument("--out-json", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_15domain_moe_m1.json"))
    args = p.parse_args()

    t0 = time.time()
    device = pick_device()
    print(f"[INFO] Loading {args.model} on {device} for 15-Domain Typed MoE Routing...", flush=True)
    local_dir = snapshot_download(args.model)
    tok = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(local_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval().to(device)
    layer_mod = model.model.layers[args.layer]
    sae = JumpReLUSAE(args.sae_repo, args.sae_file, device=device)

    # Keep BF16 backup of linear layers in CPU RAM (270M is only ~536 MB)
    target_params = [
        (n, prm) for n, prm in model.named_parameters()
        if n.endswith(".weight") and any(k in n for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    ]
    ram_orig: Dict[str, torch.Tensor] = {n: prm.detach().cpu().clone() for n, prm in target_params}

    train_labels = [y for y, _ in TRAIN_QUERIES]
    test_labels = [y for y, _ in TEST_QUERIES]

    # Fit 15-expert zero-fine-tuning prototypes once on BF16 training prototypes
    tr_res, tr_sae = extract_features(model, tok, layer_mod, sae, device, TRAIN_QUERIES)
    proto_res = fit_prototypes(tr_res, train_labels, len(DOMAIN_NAMES))
    proto_sae = fit_prototypes(tr_sae, train_labels, len(DOMAIN_NAMES))

    # Evaluate across BF16, INT8, INT4, INT3 quantization
    rows = []
    int4_hybrid_sims = None
    print("\n=== 15-Domain Gemma-3-270M + Gemma Scope 2 Neural Router Quantization Stability ===")
    print(f"{'Regime':<8} | {'Resid Top1':>10} | {'Resid Top3':>10} | {'SAE Top1':>8} | {'Hybrid Top1':>11} | {'Hybrid Top3':>11}")
    print("-" * 74)

    for bits in [None, 8, 4, 3]:
        label = "BF16" if bits is None else f"INT{bits}"
        if bits is not None:
            with torch.no_grad():
                for n, prm in target_params:
                    w = ram_orig[n].to(device=prm.device, dtype=prm.dtype)
                    prm.data.copy_(quantize_group_rtn(w, bits=bits, group_size=128))
            gc.collect()

        te_res, te_sae = extract_features(model, tok, layer_mod, sae, device, TEST_QUERIES)
        r1, r3, r_sims = eval_router(te_res, proto_res, test_labels)
        s1, _s3, s_sims = eval_router(te_sae, proto_sae, test_labels)
        h_sims = 0.55 * r_sims + 0.45 * s_sims
        h_top3 = torch.topk(h_sims, k=3, dim=-1).indices.tolist()
        h1 = sum(1 for y, row in zip(test_labels, h_top3) if row[0] == y) / len(test_labels)
        h3 = sum(1 for y, row in zip(test_labels, h_top3) if y in row) / len(test_labels)

        if bits == 4:
            int4_hybrid_sims = h_sims

        rows.append({
            "regime": label,
            "bits": bits if bits is not None else 16,
            "resid_top1": r1,
            "resid_top3": r3,
            "sae_top1": s1,
            "hybrid_top1": h1,
            "hybrid_top3": h3,
        })
        print(f"{label:<8} | {100*r1:9.1f}% | {100*r3:9.1f}% | {100*s1:7.1f}% | {100*h1:10.1f}% | {100*h3:10.1f}%")

    # Stream INT4-quantized Router scores into META Ring-0 Gate -> Live Sibling Experts -> LEX Firewall
    scores_payload = {"records": []}
    if int4_hybrid_sims is not None:
        for (exp_id, query), sim_row in zip(TEST_QUERIES, int4_hybrid_sims.tolist()):
            lo = min(sim_row)
            hi = max(sim_row)
            span = max(hi - lo, 1e-6)
            scores_q16 = [int(round(((v - lo) / span) * 65536.0)) for v in sim_row]
            scores_payload["records"].append({
                "query": query,
                "expected_id": exp_id,
                "scores_q16": scores_q16,
            })

    tmp_scores = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".tmp_int4_scores.json")
    with open(tmp_scores, "w") as f:
        json.dump(scores_payload, f)

    meta_e2e_out = ""
    if os.path.isfile(args.meta_bin):
        print("\n[INFO] Executing End-to-End INT4 Neural Router -> META Ring-0 -> Live 15 Experts -> LEX Firewall...", flush=True)
        proc = subprocess.run([args.meta_bin, "bench-moe", "--scores-json", tmp_scores], capture_output=True, text=True, check=True)
        meta_e2e_out = proc.stdout.strip()
        print(meta_e2e_out)

    if os.path.exists(tmp_scores):
        os.remove(tmp_scores)

    elapsed = time.time() - t0
    out_obj = {
        "model": args.model,
        "sae_repo": args.sae_repo,
        "sae_file": args.sae_file,
        "train_queries": len(TRAIN_QUERIES),
        "blind_test_queries": len(TEST_QUERIES),
        "elapsed_sec": elapsed,
        "quant_router_table": rows,
        "meta_int4_end_to_end": meta_e2e_out,
    }
    with open(args.out_json, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[INFO] Saved results to {args.out_json} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
