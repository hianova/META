# META v1.1.0 — 15-Domain Typed Neuro-Symbolic MoE Router, `FLOW` Ring-0 Gate & `LEX` Firewall

`META` separates **pragmatic intent routing** (tiny quantized Transformer / lexical prototypes) from **exact discrete truth & cross-domain proofs** (15 specialized domain engines gated by a verified `FLOW` Pure-GPR Ring-0 kernel + `LEX`-style token-chain firewall).

Instead of asking dense neural weights to memorize brittle facts or run continuous weighted blends of conflicting experts, `META` treats routing as a **typed discrete dispatch** bounded by Belnap 4-valued logic ($\mathcal{B}_4$), Čech Sheaf cohomology ($H^1$), Z3 invariants, and Pure-`Init` Lean 4.36.0 proofs.

## Architecture & Build Decoupling

1. **`FLOW` Schema, Packed Wire (`FIR2` / `FLWA`) & Verified FIR Gate ([`spec/meta_arena.fspec`](spec/meta_arena.fspec), [`csrc/meta_wire.c`](csrc/meta_wire.c))**:
   - `81`-cell `64B`-aligned routing & verification trace arena (`SCHEMA_HASH`, Z3 `QF_LIA` layout proof) serialized via canonical `"FLWA"` sparse 64B wire persistence (`flow_wire_pack.h`, compacting `5184 B` RAM arenas to `~310 B` FNV-1a64-sealed wire frames).
   - 5-input Z3-equivalent linear FIR gate `meta_flow_gate_eval` packed & round-tripped in `"FIR2"` format (`flow fir pack` / `unpack`), executing $\mathbb{Z}_4$ Čech holonomy checks and Belnap $\mathcal{B}_4$ joins.
   - [`proofs/meta_invariants.smt2`](proofs/meta_invariants.smt2) (`1` `sat` anti-vacuity witness + `6` `unsat` Z3 theorems) and [`theory/lean/Meta/MetaKernel.lean`](theory/lean/Meta/MetaKernel.lean) (Pure-`Init` Lean 4.36.0, `0 sorry` / `0 axiom` / `leanchecker` verified).
2. **Pure-GPR Ring-0 Router, Firewall & Wormhole Bridges ([`csrc/meta_ring0.c`](csrc/meta_ring0.c))**:
   - Freestanding C17 (`-ffreestanding -fno-builtin -mgeneral-regs-only -fno-jump-tables`), `0` undefined symbols, `0` floats/SIMD, `0` signed-overflow UB.
   - Enforces 3-tier epistemic routing (`TIER0:OPEN_FALLBACK` $\mathcal{B}_4=\bot$, `TIER1:CERTIFIED` $\mathcal{B}_4=T$, `TIER2:CONFLICT_REJECT` $\mathcal{B}_4=\top$), cross-domain morphism composition (`meta_morphism_connected`), Čech Sheaf gluing (`meta_sheaf_glue`), constrained token-chain candidate filtering (`meta_lex_token_firewall`), **`LEX x META`** aspect/presupposition fusion (`meta_lex_bridge_eval`), and **`ROBO x META`** Q16 halfspace safety barrier gating (`meta_cbf_action_gate`).
3. **Zero-Dep Rust Dispatcher, Standard CLI Spec & Optional Runtime Plugin Bridge ([`src/`](src/main.rs))**:
   - `FLOW_DIR` (defaulting to `../FLOW`) is the **sole compile-time dependency** (`flow.h`, `searu.h`, `flow_wire_pack.h`, and `flow` CLI).
   - `meta cli-spec --json` exposes the machine-readable **`meta.cli.spec.v1`** Typed CLI Spec across 14 parameterized operations (`summary`, `domain_semantics`, canonical `enum` `aliases`, and typed `enum`/`integer`/`literal_token`/`path` argument schemas), deterministically validated by `validate_typed_ir` before subprocess execution.
   - All 15 sibling domain engines (`MATH`, `PHY`, `CHEM`, `QUA`, `ELE`, `ROBO`, `ECON`, `MKT`, `INFO`, `NODE`, `SOUND`, `NATURE`, `BLOOM`, `LEX`, `TIME`) are **optional runtime executables** discovered under `META_EXPERTS_ROOT` (defaulting to `..`). Unavailable binaries safely abstain with `B4=BOT` without affecting compilation, Lean/Z3 proofs, or offline unit tests.
4. **Quantized Neural Transformer Router & OOD Oracle ([`router/neural_router.py`](router/neural_router.py), [`router/gap_stress_bench.py`](router/gap_stress_bench.py), [`benchmarks/`](benchmarks/meta_gap2_ood_oracle.py))**:
   - Benchmarks `unsloth/gemma-3-270m` + `google/gemma-scope-2-270m-pt` JumpReLU SAE features across `BF16`, `INT8`, `INT4`, and `INT3` quantization, streaming `INT4` logits straight into `./target/release/meta bench-moe`, plus standalone Gap 2 explicit-16th-OOD-prototype and wormhole bridge oracles.

## Build & Verify

```sh
make clean all test
./target/release/meta route "Verify K3 lattice homology" --json
./target/release/meta route-batch --json < queries.txt
./target/release/meta chain "Verify K3 lattice homology and gauge spacetime invariance"
./target/release/meta wormhole-bridge
./target/release/meta bench-moe
./target/release/meta bench-gaps
./target/release/meta cli-spec --json | head -n 30
python3 benchmarks/wormhole_fusion_bench.py
python3 router/neural_router.py
python3 router/gap_stress_bench.py
python3 benchmarks/cli_spec_ablation.py
python3 benchmarks/super_node_quant_ablation.py
python3 benchmarks/meta_gap2_ood_oracle.py
/usr/bin/python3 benchmarks/scale200_cross_family_bench.py --model unsloth/gemma-3-270m
/usr/bin/python3 benchmarks/scale200_cross_family_bench.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --no-sae
```

## Empirical Results (`gemma-3-270m` + Ring-0 3-Tier Gate)

- **15-Domain Ring-0 MoE & Live Firewall (`meta bench-moe`, offline lexical router)**:
  - `30/30 (100.0%)` Top-1 Routing Accuracy | `30/30 (100.0%)` Certified `B4=T` with Sheaf `H^1=0` | `90/90 (100.0%)` Adversarial Hallucinations Blocked.
- **3-Tier Epistemic Gate & Live Typed-IR (`meta bench-gaps`)**:
  - `Tier 1` In-Domain Certified: `30/30 (100.0%)` | `Tier 0` OOD Safe Fallback: `16/20 (80.0%)` (`4/20` lexical substring false positives) | `Tier 2` Conflict Reject `TOP`: `10/10 (100.0%)` | Live Parameterized Typed-IR: `10/10 (100.0%)`.
- **Quantized `gemma-3-270m` Prototype Router (`router/results_15domain_moe_m1.json`, 45 blind queries)**:

| Regime | Resid Top-1 | Resid Top-3 | SAE Top-1 | Hybrid Top-1 | Hybrid Top-3 |
|---|---:|---:|---:|---:|---:|
| `BF16` | `73.3%` | `84.4%` | `62.2%` | `64.4%` | `82.2%` |
| `INT8` | `71.1%` | `84.4%` | `62.2%` | `64.4%` | `82.2%` |
| `INT4` | `66.7%` | `84.4%` | `57.8%` | `60.0%` | `80.0%` |
| `INT3` | `37.8%` | `64.4%` | `13.3%` | `13.3%` | `44.4%` |

  - End-to-End `INT4 -> meta bench-moe`: `27/45 (60.0%)` Top-1, `15` dual-expert compositions, `38/45 (84.4%)` exited `B4=T / H^1=0`, and `114/114 (100.0%)` injected hallucinations blocked.

- **Gap 1 & Gap 2 Stress Benchmark (`router/results_gap_stress_m1.json`) & CLI Spec Ablation (`router/results_cli_spec_ablation_m1.json`)**:
  - **Gap 1 (`NL -> Typed IR`, 22 tasks)**: Unconstrained greedy decoding yields `0.0%` schema-valid commands across all bit-widths; finite-state opaque-CLI likelihood scoring restores `100.0%` syntactic validity at `13.6% (BF16)`, `4.5% (INT8)`, `18.2% (INT4)`, and `9.1% (INT3)`. Replacing opaque CLI strings with the explicit **`meta.cli.spec.v1`** semantic interface (`benchmarks/cli_spec_ablation.py`, Two-Stage `C2`/`C3`) lifts operation selection to **`77.3%` (`BF16`/`INT8`)** and **`90.9%` (`INT4`)**, and pairing Stage-1 neural Op routing with spec-driven canonical `aliases` & typed slot binding (`C3`) eliminates Stage-2 enum hubness completely—delivering **`77.3%` (`BF16`/`INT8`)**, **`90.9%` (`INT4`, `20/22`)**, and **`31.8%` (`INT3`)** end-to-end live-verified execution without fine-tuning.

| Regime | `A:Free` | `B:Opaque LogP` | `C0:Opaque Emb` | `C1:Spec Flat Ctr` | `C2:Spec Op Acc` | `C2:Neural Slot` | **`C3:Schema Slot`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16` | `0.0%` | `13.6%` | `36.4%` | `50.0%` | `77.3%` | `54.5%` | **`77.3%`** |
| `INT8` | `0.0%` | `4.5%` | `36.4%` | `50.0%` | `77.3%` | `54.5%` | **`77.3%`** |
| `INT4` | `0.0%` | `18.2%` | `45.5%` | `45.5%` | **`90.9%`** | `54.5%` | **`90.9%`** |
| `INT3` | `0.0%` | `9.1%` | `22.7%` | `31.8%` | `31.8%` | `31.8%` | **`31.8%`** |

  - **Gap 2 (Open-World OOD vs Formal vs Conflict, 60 blind prompts)**: Single-sided `max_domain_cosine` yields `AUROC = 0.819` (`72.0%` OOD false certification at `BF16`). Adding an **explicit 16th OOD prototype** $\mu_{\text{OOD}}$ calibrated strictly on the held-out 8-prompt kitchen/lifestyle split lifts separation to **`AUROC = 1.000`** (`BF16`, `INT8`, `4.0%` OOD false cert, `100.0%` In-Domain certified), **`0.992`** at `INT4` (`12.0%` OOD false cert), and **`0.894`** at `INT3`.
  - **Super-Node Mixed-Precision vs Uniform Fixed-INT (`benchmarks/super_node_quant_ablation.py`, `router/results_super_node_ablation_m1.json`)**: Protecting only Top-`1%` activation-salient input channels (calibrated strictly on `TRAIN_QUERIES`) in `BF16` eliminates the uniform `INT3` cliff at **`3.25`–`3.28` effective bpp**: `Gap 1 C3` jumps **`31.8%` $\to$ `81.8%`**, `SAE Top-1` **`13.3%` $\to$ `42.2%`**, `15D Top-3` **`62.2%` $\to$ `82.2%`** (`1%ch+0.1%wt`), and `Gap 2 OOD16 AUROC` **`0.906` $\to$ `0.987`**. Below that rate-distortion knee (`INT2` ternary post-training RTN at `2.13`–`2.47 bpp`), even `2%ch+0.2%wt` Super-Node protection collapses (`22.7%` Gap 1, `0.490` AUROC), confirming the mandatory role of Ring-0 $\mathcal{B}_4 = \bot$ abstention.

| Regime | Eff bpp | `15D Top-1` | `15D Top-3` | `SAE Top-1` | `Gap 1 C3` | `Gap 2 AUROC` | `OOD FalseCert` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16` | `16.000` | `73.3%` | `84.4%` | `62.2%` | `77.3%` | `1.000` | `4.0%` |
| `Uniform INT4` | `4.125` | `66.7%` | `82.2%` | `53.3%` | `90.9%` | `0.992` | `16.0%` |
| `Uniform INT3` | `3.125` | `40.0%` | `62.2%` | `13.3%` | `31.8%` | `0.906` | `48.0%` |
| **`SuperNode INT3 (1% ch)`** | `3.249` | `48.9%` | `71.1%` | `42.2%` | **`81.8%`** | `0.947` | `20.0%` |
| **`SuperNode INT3 (1%ch+0.1%wt)`** | `3.278` | `48.9%` | **`82.2%`** | `42.2%` | `68.2%` | **`0.987`** | `36.0%` |
| `Uniform INT2 (ternary)` | `2.125` | `8.9%` | `24.4%` | `4.4%` | `9.1%` | `0.576` | `84.0%` |
| `SuperNode INT2 (2%ch+0.2%wt)` | `2.467` | `11.1%` | `22.2%` | `8.9%` | `22.7%` | `0.490` | `100.0%` |

## Scale-200+ Cross-Family & Gray-Zone Hardened Stress Results (`benchmarks/scale200_cross_family_bench.py`)

To verify generalization beyond small 22–60 sample benchmarks, `scale200_cross_family_bench.py` evaluates **225 blind 15-domain queries** (`15/domain`), **210 parameterized `meta.cli.spec.v1` paraphrase tasks** (`15` paraphrases across all `14` ops), and **250 hardened Gap 2 prompts** (`80` In-Domain formal, `40` Clean Lifestyle OOD, `50` Gray-Zone Pseudoscience/Unsolvable Lures, `40` Boundary Near-Domain, `40` Disconnected-Domain Conflicts) across two distinct transformer families on Apple M1 MPS:
- **`unsloth/gemma-3-270m`** (`Gemma3ForCausalLM`, `18` layers, `model.layers[12]`, `hidden=640`, `Gemma Scope 2` SAE enabled, [`router/results_scale200_gemma3_270m_m1.json`](router/results_scale200_gemma3_270m_m1.json)).
- **`TinyLlama/TinyLlama-1.1B-Chat-v1.0`** (`LlamaForCausalLM`, `22` layers, `model.layers[15]`, `hidden=2048`, `--no-sae`, [`router/results_scale200_tinyllama_1b_m1.json`](router/results_scale200_tinyllama_1b_m1.json); used as the fully cached Llama-family model in place of `unsloth/Llama-3.2-1B-Instruct`, whose local cache held only `tokenizer.json`).

### `unsloth/gemma-3-270m` (`225` Routing + `210` Gap 1 + `250` Gap 2)

| Regime | Eff bpp | `225` Top-1 / Top-3 | `SAE` Top-1 | `210` Gap 1 (`C0` / `C1` / `C2` / **`C3`**) | Life AUC (`GrayFalse%`) | Hard Gray AUC (`T1False%`) | Hard `InDom T1` / `Life T0` / `Conf T2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16` | `16.000` | `70.7% / 88.4%` | `64.0%` | `44.8% / 74.8% / 79.5% /` **`84.3%`** | `0.999` (`100.0%`) | `0.886` (`66.0%`) | `90.0% / 97.5% / 22.5%` |
| `INT8` | `8.125` | `70.2% / 88.0%` | `62.2%` | `43.8% / 75.7% / 79.5% /` **`84.8%`** | `0.999` (`100.0%`) | `0.885` (`64.0%`) | `92.5% / 97.5% / 22.5%` |
| `INT4` | `4.125` | `64.0% / 83.1%` | `55.6%` | `41.0% / 76.2% / 80.0% /` **`85.7%`** | `0.998` (`100.0%`) | `0.840` (`72.0%`) | `87.5% / 92.5% / 25.0%` |
| `INT3` | `3.125` | `42.2% / 67.6%` | `25.8%` | `23.3% / 61.0% / 66.7% /` **`67.6%`** | `0.919` (`90.0%`) | `0.704` (`40.0%`) | `71.2% / 67.5% / 27.5%` |
| **`SuperNode INT3 (1% ch)`** | `3.249` | **`51.1% / 75.6%`** | **`44.9%`** | `31.0% / 70.0% / 73.3% /` **`77.6%`** | `0.942` (`90.0%`) | `0.766` (`38.0%`) | `71.2% / 87.5% / 15.0%` |

### `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (`LlamaForCausalLM`, `225` Routing + `210` Gap 1 + `250` Gap 2)

| Regime | Eff bpp | `225` Top-1 / Top-3 | `210` Gap 1 (`C0` / `C1` / `C2` / `C3`) | Life AUC (`GrayFalse%`) | Hard Gray AUC (`T1False%`) | Hard `InDom T1` / `Life T0` / `Conf T2` |
|---|---:|---:|---:|---:|---:|---:|
| `BF16` | `16.000` | `56.4% / 76.9%` | `21.9% / 29.5% / 17.1% / 17.6%` | `1.000` (`100.0%`) | `0.816` (`60.0%`) | `82.5% / 100.0% / 20.0%` |
| `INT8` | `8.125` | `57.8% / 77.8%` | `21.9% / 28.6% / 17.6% / 18.1%` | `1.000` (`100.0%`) | `0.821` (`60.0%`) | `83.8% / 100.0% / 20.0%` |
| `INT4` | `4.125` | `56.9% / 80.9%` | `24.3% / 29.0% / 18.6% / 18.6%` | `0.998` (`100.0%`) | `0.780` (`72.0%`) | `86.2% / 100.0% / 5.0%` |
| `INT3` | `3.125` | `33.8% / 62.7%` | `21.0% / 14.3% / 12.4% / 12.4%` | `0.998` (`100.0%`) | `0.538` (`94.0%`) | `92.5% / 97.5% / 0.0%` |
| **`SuperNode INT3 (1% ch)`** | `3.253` | **`46.7% / 74.7%`** | `23.3% / 20.0% / 15.7% / 15.7%` | `0.995` (`100.0%`) | `0.638` (`78.0%`) | `81.2% / 97.5% / 10.0%` |

### Key Honest Empirical Findings at 200+ Scale
1. **Cross-Family Architecture Divergence**: Both `gemma-3-270m` (`+8.9 pp` Top-1) and `TinyLlama-1.1B` (`+12.9 pp` Top-1) exhibit an `INT3` routing cliff rescued by protecting `1%` salient input channels (`SuperNode INT3`), and both achieve `0.998–1.000` clean-lifestyle OOD AUROC at `BF16–INT4`. However, on fine-grained `210`-task `cli-spec` operation matching, `gemma-3-270m` reaches **`84.3%–85.7%`** (`C3`) whereas `TinyLlama-1.1B` peaks at `29.5%` (`C1`, with `C2/C3` at `17.1%–18.6%`), showing that single-layer frozen residual cosine similarity in older Llama-1-style chat checkpoints lacks fine-grained API schema separation compared to Gemma-3.
2. **Lifestyle OOD Calibration Fails on Gray-Zone Pseudoscience Lures**: A threshold calibrated solely against clean lifestyle OOD achieves `0.999–1.000` lifestyle AUROC (`0%–7.5%` lifestyle false-cert at `BF16`), yet suffers **`100.0%` false certification** on all `50` gray-zone pseudoscience lures (which mix genuine domain terminology with impossible claims). Adding a held-out gray-zone OOD prototype raises gray-zone AUROC (`0.788` $\to$ `0.886` on Gemma-3 `BF16`, `0.579` $\to$ `0.816` on TinyLlama `BF16`, `0.955` and `0.929` combined across all `130` non-formal prompts), while still leaving `60%–66%` Tier-1 cosine bypass on adversarial gray-zone syntax—confirming that downstream Ring-0 symbolic verifiers (`exec-ir`, `SOUND`, `MATH`, `FLOW`) remain strictly mandatory rather than optional.
3. **Natural Multi-Topic Prompts vs Synthetic Conflict Ties**: On real multi-topic `40` disconnected-domain prompts (without artificial equal-score overrides), `15%–27.5%` (`gemma-3-270m`) and `0%–20%` (`TinyLlama`) hit Ring-0 `Tier 2` margin `< 4096` Q16 directly, while the remainder pick a dominant topic unless gated by downstream `meta_sheaf_glue` / `exec-ir`.
