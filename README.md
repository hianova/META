# META v1.0.0 — 15-Domain Typed Neuro-Symbolic MoE Router, `FLOW` Ring-0 Gate & `LEX` Firewall

`META` separates **pragmatic intent routing** (tiny quantized Transformer / lexical prototypes) from **exact discrete truth & cross-domain proofs** (15 specialized domain engines gated by a verified `FLOW` Pure-GPR Ring-0 kernel + `LEX`-style token-chain firewall).

Instead of asking dense neural weights to memorize brittle facts or run continuous weighted blends of conflicting experts, `META` treats routing as a **typed discrete dispatch** bounded by Belnap 4-valued logic ($\mathcal{B}_4$), Čech Sheaf cohomology ($H^1$), and Z3 formal invariants.

## Architecture & Build Decoupling

1. **`FLOW` Schema & Verified FIR Gate ([`spec/meta_arena.fspec`](spec/meta_arena.fspec), [`spec/meta_gate_{a,b}.fasm`](spec/meta_gate_a.fasm))**:
   - `81`-cell `64B`-aligned routing & verification trace arena (`SCHEMA_HASH`, Z3 `QF_LIA` layout proof).
   - 5-input Z3-equivalent linear FIR gate `meta_flow_gate_eval` executing $\mathbb{Z}_4$ Čech holonomy checks and Belnap $\mathcal{B}_4$ joins.
   - [`proofs/meta_invariants.smt2`](proofs/meta_invariants.smt2) (`1` `sat` anti-vacuity witness + `6` `unsat` theorems proving margin abstention soundness, static-proof firewall soundness, contradiction preservation `T ⊔ F = TOP`, Sheaf $H^1$ token dominance, bounded 15-expert mask safety, and Check 7 OOD epistemic separation).
2. **Pure-GPR Ring-0 Router & Firewall Kernel ([`csrc/meta_ring0.c`](csrc/meta_ring0.c))**:
   - Freestanding C17 (`-ffreestanding -fno-builtin -mgeneral-regs-only -fno-jump-tables`), `0` undefined symbols, `0` floats/SIMD, `0` signed-overflow UB.
   - Enforces 3-tier epistemic routing (`TIER0:OPEN_FALLBACK` $\mathcal{B}_4=\bot$, `TIER1:CERTIFIED` $\mathcal{B}_4=T$, `TIER2:CONFLICT_REJECT` $\mathcal{B}_4=\top$), cross-domain morphism composition (`meta_morphism_connected`), Čech Sheaf gluing (`meta_sheaf_glue`), and constrained token-chain candidate filtering (`meta_lex_token_firewall`).
3. **Zero-Dep Rust Dispatcher & Optional Runtime Plugin Bridge ([`src/`](src/main.rs))**:
   - `FLOW_DIR` (defaulting to `../FLOW`) is the **sole compile-time dependency** (`flow.h` / `searu.h` headers + `flow` schema/FIR toolchain).
   - All 15 sibling domain engines (`MATH`, `PHY`, `CHEM`, `QUA`, `ELE`, `ROBO`, `ECON`, `MKT`, `INFO`, `NODE`, `SOUND`, `NATURE`, `BLOOM`, `LEX`, `TIME`) are **strictly optional runtime executables** discovered under `META_EXPERTS_ROOT` (defaulting to `..`). Unavailable binaries safely abstain with `B4=BOT` without affecting compilation, Ring-0 proofs, or offline unit tests.
4. **Quantized Neural Transformer Router ([`router/neural_router.py`](router/neural_router.py), [`router/gap_stress_bench.py`](router/gap_stress_bench.py))**:
   - Uses `unsloth/gemma-3-270m` + `google/gemma-scope-2-270m-pt` JumpReLU SAE features across `BF16`, `INT8`, `INT4`, and `INT3` quantization, streaming `INT4` logits straight into `./target/release/meta bench-moe`.

## Build & Verify

```sh
make clean all test
./target/release/meta route "Verify K3 lattice homology"
./target/release/meta chain "Verify K3 lattice homology and gauge spacetime invariance"
./target/release/meta bench-moe
./target/release/meta bench-gaps
python3 router/neural_router.py
python3 router/gap_stress_bench.py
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

- **Gap 1 & Gap 2 Stress Benchmark (`router/results_gap_stress_m1.json`)**:
  - **Gap 1 (`NL -> Typed IR`, 22 tasks)**: Unconstrained greedy decoding yields `0.0%` schema-valid commands across all bit-widths; finite-state schema constraints restore **`100.0%`** syntactic validity across `BF16/INT8/INT4/INT3`, while exact/live-certified unaligned base-LM likelihood scoring sits at `13.6% (BF16)`, `4.5% (INT8)`, `18.2% (INT4)`, and `9.1% (INT3)` — confirming small quantized base LMs are suited to prototype/centroid routing (`84.4%` Top-3 at `INT4`) rather than unconstrained generative CLI emission.
  - **Gap 2 (Open-World OOD vs Formal vs Conflict, 60 blind prompts)**: In-Domain vs OOD `AUROC = 0.819 (BF16)`, `0.800 (INT8)`, `0.650 (INT4)`, `0.354 (INT3)`; disconnected-domain conflict rejection reaches `90.0%` at `BF16/INT8`, while a single-sided `max_domain_cosine` floor (`0.9718`) without an explicit 16th OOD centroid still yields `72.0%` OOD false routing at `BF16`.
