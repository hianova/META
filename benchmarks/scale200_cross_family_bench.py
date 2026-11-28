#!/usr/bin/env python3
"""
Scale-200+ Cross-Model-Family & Hardened Gray-Zone OOD Benchmark
(`benchmarks/scale200_cross_family_bench.py`):
  1. 225-Query 15-Domain Neural Routing (15 blind queries per domain x 15 experts).
  2. 210-Task Gap 1 Parameterized `meta cli-spec --json` + Super-Node Quantization Ablation
     across BF16, INT8, INT4, INT3, and SuperNode INT3 (1% ch), comparing C0/C1/C2/C3.
  3. 250-Prompt Gap 2 Hardened OOD & Adversarial Stress Test:
       - 80 In-Domain formal queries
       - 40 Clean Lifestyle OOD prompts
       - 50 Gray-Zone Pseudoscience / Unsolvable Lures
       - 40 Boundary Ambiguous Near-Domain Prompts
       - 40 Disconnected-Domain Conflicts
     Reports BOTH lifestyle-calibrated AND gray-zone-hardened OOD metrics honestly,
     including full Tier0/Tier1/Tier2 matrix, AUROC, and false-certification rates.

Supports both Gemma-3 (`unsloth/gemma-3-270m`) and Llama-architecture models
(`TinyLlama/TinyLlama-1.1B-Chat-v1.0` / `unsloth/Llama-3.2-1B-Instruct`) using
cached weights on Apple M1 MPS / CUDA / CPU.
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
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
for _p in (ROUTER_DIR, BENCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cli_spec_ablation as csa  # noqa: E402
import gap_stress_bench as gsb  # noqa: E402
import neural_router as nr  # noqa: E402
import super_node_quant_ablation as snqa  # noqa: E402

# Exact symmetric cross-domain morphism edges from csrc/meta_ring0.c
MORPHISM_EDGES = {
    (0, 1), (0, 2), (0, 3), (0, 6), (0, 8), (0, 10), (0, 11),
    (1, 2), (1, 3), (1, 4), (1, 5), (1, 11), (1, 12),
    (3, 4), (4, 5), (4, 9), (4, 12),
    (6, 7), (6, 8), (7, 8), (7, 11), (7, 14),
    (8, 9), (8, 13), (8, 14),
    (10, 11), (10, 13), (10, 14), (13, 14),
}


def is_morphism_connected(a: int, b: int) -> bool:
    if a == b:
        return True
    lo, hi = (a, b) if a < b else (b, a)
    return (lo, hi) in MORPHISM_EDGES


# ---------------------------------------------------------------------------
# 1. 225-Query 15-Domain Blind Test Suite (15 per domain, disjoint from TRAIN_QUERIES)
# ---------------------------------------------------------------------------
BLIND_225_QUERIES: List[Tuple[int, str]] = [
    # 0: MATH (15)
    (0, "Compute the signature and Witt index of an even unimodular quadratic form."),
    (0, "Determine the cellular Betti numbers of the real projective plane manifold."),
    (0, "Prove that every finite subgroup of a multiplicative field is cyclic."),
    (0, "Calculate the Euler characteristic of a genus-three compact orientable surface."),
    (0, "Verify elliptic curve point-addition associativity over a finite prime field."),
    (0, "Classify compact four-manifolds via intersection pairings and surgery L-groups."),
    (0, "Construct an explicit isomorphism between two quotient polynomial rings."),
    (0, "Compute Z/2Z torsion cohomology generators on a non-orientable Klein bottle."),
    (0, "Analyze prime gaps using sieve bounds and Dirichlet L-function zeros."),
    (0, "Evaluate determinant invariants of the rank-sixteen doubled root lattice."),
    (0, "Determine whether a given bilinear pairing is positive definite or indefinite."),
    (0, "Count integer lattice points inside a dilated convex polytope via Ehrhart polynomials."),
    (0, "Prove homology invariance under continuous homotopy equivalence of CW complexes."),
    (0, "Factor ideals into prime ideals inside a Dedekind ring of integers."),
    (0, "Verify zero-knowledge pairing checks over BN254 twisted elliptic curves."),
    # 1: PHY (15)
    (1, "Compute proper-time geodesics near a rotating Kerr black hole horizon."),
    (1, "Verify Lorentz boost invariance of the electromagnetic field-strength tensor."),
    (1, "Solve the Klein-Gordon wave equation along a discrete causal diamond grid."),
    (1, "Measure SU2 lattice gauge plaquette Wilson loops at strong coupling."),
    (1, "Analyze non-thermalizing quantum many-body scar revival periods in Rydberg chains."),
    (1, "Derive Euler-Lagrange equations for a covariant Yang-Mills gauge connection."),
    (1, "Check causal light-cone propagation bounds in finite-difference wavefields."),
    (1, "Compute relativistic four-momentum conservation in inelastic Compton scattering."),
    (1, "Evaluate Noether stress-energy tensor divergence in curved spacetime metrics."),
    (1, "Track soliton phase shifts across integrable sine-Gordon field collisions."),
    (1, "Test gauge-fixing Faddeev-Popov determinant positivity on small lattices."),
    (1, "Calculate gravitational lensing deflection angles in weak Schwarzschild fields."),
    (1, "Simulate classical U1 gauge electric flux conservation via Gauss law."),
    (1, "Compute spin-orbit precession rates for relativistic gyroscopes in orbit."),
    (1, "Verify Hamiltonian energy preservation under symplectic Verlet integration."),
    # 2: CHEM (15)
    (2, "Compute FCI correlation energy for stretched beryllium hydride bond cleavage."),
    (2, "Optimize molecular geometry of benzene using analytic Hartree-Fock gradients."),
    (2, "Estimate activation enthalpy barriers for heterogeneous ammonia catalysis."),
    (2, "Evaluate atomic orbital overlap matrices in a Gaussian contracted basis set."),
    (2, "Predict proton affinity shifts across substituted pyridine heterocyclic rings."),
    (2, "Calculate singlet-triplet energy gaps for conjugated organic diradical molecules."),
    (2, "Screen transition-metal ligand binding energies for CO2 reduction catalysts."),
    (2, "Quantify basis-set superposition error in water-dimer hydrogen bonding."),
    (2, "Determine molecular dipole moments from self-consistent electron density."),
    (2, "Compute vibrational zero-point energy corrections for methane combustion steps."),
    (2, "Analyze HOMO-LUMO orbital gaps in donor-acceptor conjugated polymers."),
    (2, "Simulate ab initio Born-Oppenheimer molecular dynamics of proton transfer."),
    (2, "Calculate redox potentials of solvated ferrocene complexes via DFT."),
    (2, "Measure covalent bond order and Mulliken population charges in carbonyls."),
    (2, "Predict regioselectivity of Diels-Alder cycloaddition from frontier orbitals."),
    # 3: QUA (15)
    (3, "Compile a rotated surface-code CNOT lattice surgery schedule with minimal depth."),
    (3, "Decode X and Z check syndromes using minimum-weight perfect matching."),
    (3, "Estimate logical error suppression per code-distance step under depolarizing noise."),
    (3, "Synthesize fault-tolerant Clifford+T decompositions for phase-rotation gates."),
    (3, "Benchmark qLDPC hypergraph-product code decoding latency under circuit noise."),
    (3, "Compute magic-state distillation overhead for 15-to-1 Bravyi-Kitaev factories."),
    (3, "Verify ML-DSA post-quantum lattice signature rejection sampling security."),
    (3, "Simulate stabilizer tableau propagation for a 50-qubit GHZ state circuit."),
    (3, "Analyze Shor period-finding modular exponentiation qubit ancilla counts."),
    (3, "Bound coherent error accumulation across concatenated Steane error correction."),
    (3, "Optimize Kyber number-theoretic transform butterflies for post-quantum KEM."),
    (3, "Measure syndrome extraction crosstalk between adjacent superconducting transmons."),
    (3, "Check fault-tolerance flag-qubit conditions for weight-four parity measurements."),
    (3, "Compile variational quantum eigensolver ansatz circuits into native CZ gates."),
    (3, "Evaluate quantum phase estimation precision bits against T-gate count budgets."),
    # 4: ELE (15)
    (4, "Verify Kalman-Yakubovich-Popov passivity of a multi-port S-parameter network."),
    (4, "Simulate masked AES S-box power traces in cycle-accurate Verilator RTL."),
    (4, "Design microstrip impedance-matching stubs for 28 GHz phased-array antennas."),
    (4, "Check causality and Kramers-Kronig dispersion in high-speed PCB channels."),
    (4, "Measure differential electromagnetic side-channel leakage from SRAM bitlines."),
    (4, "Analyze buck-converter switching ripple and PDN decoupling capacitor impedance."),
    (4, "Run formal equivalence checks on pipelined GF256 hardware multiplier RTL."),
    (4, "Compute skin-effect conductor attenuation in differential stripline pairs."),
    (4, "Verify CMOS setup and hold timing margins under worst-case PVT corners."),
    (4, "Synthesize glitch-resistant threshold-implementation logic gates in Verilog."),
    (4, "Evaluate scattering matrix reciprocity and insertion loss across RF filters."),
    (4, "Simulate ground-bounce simultaneous switching noise on BGA IC packages."),
    (4, "Check electrostatic discharge clamp triggering currents in silicon I/O pads."),
    (4, "Optimize clock-tree skew and dynamic IR drop in 5nm FinFET macros."),
    (4, "Verify electromagnetic shielding effectiveness of slotted metallic enclosures."),
    # 5: ROBO (15)
    (5, "Enforce joint-torque and angular-velocity constraints on a 6-DoF manipulator."),
    (5, "Filter vision-language-action wrist commands through a control barrier shield."),
    (5, "Generate dynamically feasible bipedal ZMP footstep plans in MuJoCo."),
    (5, "Prevent self-collision between dual robotic arms during bimanual assembly."),
    (5, "Compute inverse kinematics solutions with singularity avoidance near workspace bounds."),
    (5, "Clamp end-effector contact forces during compliant peg-in-hole insertion."),
    (5, "Verify Lyapunov stability of an inverted-pendulum balance controller."),
    (5, "Plan minimum-jerk Cartesian gripper trajectories around dynamic obstacles."),
    (5, "Monitor actuator thermal saturation during sustained quadruped trotting."),
    (5, "Estimate contact friction cones for multifinger dexterous object grasping."),
    (5, "Detect slip onset from tactile fingertip array readings before drop occurs."),
    (5, "Enforce forward-invariance of safe workspace halfspaces for mobile manipulators."),
    (5, "Tune impedance control damping ratios for human-robot physical handover."),
    (5, "Verify emergency stop braking distances under payload inertia uncertainty."),
    (5, "Synchronize whole-body quadratic programming torque commands at one kilohertz."),
    # 6: ECON (15)
    (6, "Prove truthful dominant-strategy incentive compatibility in VCG auctions."),
    (6, "Audit clearinghouse initial-margin waterfalls against simultaneous member defaults."),
    (6, "Compute super-replicating martingale bounds on path-dependent barrier payoffs."),
    (6, "Verify Myerson virtual valuation monotonicity for optimal mechanism revenue."),
    (6, "Check dynamic risk-constraint compliance across leveraged institutional desks."),
    (6, "Analyze Nash equilibrium uniqueness in two-sided matching market games."),
    (6, "Test combinatorial spectrum auction bids for core-selecting pricing stability."),
    (6, "Detect regulatory capital arbitrage across cross-booked derivative exposures."),
    (6, "Solve Stackelberg principal-agent moral hazard contracts under limited liability."),
    (6, "Compute Arrow-Debreu general equilibrium prices in exchange economies."),
    (6, "Evaluate bilateral collateral haircutting rules under systemic fire-sale stress."),
    (6, "Verify no-arbitrage fundamental theorem dual measures on discrete payoff trees."),
    (6, "Design budget-balanced double-auction clearing rules for grid energy trading."),
    (6, "Assess systemic contagion multipliers across interbank lending networks."),
    (6, "Test reserve-price optimality in sequential procurement bidding mechanisms."),
    # 7: MKT (15)
    (7, "Calibrate SVI implied-volatility smiles free of butterfly and calendar arbitrage."),
    (7, "Measure limit-order-book queue imbalance and short-horizon price impact."),
    (7, "Decompose equity portfolio Value-at-Risk and expected shortfall under fat tails."),
    (7, "Estimate variance-swap fair strike from out-of-the-money strip options."),
    (7, "Model adverse selection spreads in high-frequency market-making quotes."),
    (7, "Backtest maximum drawdown and Sharpe stability under volatility clustering."),
    (7, "Fit Heston stochastic volatility parameters to SPX option surface snapshots."),
    (7, "Compute cross-gamma hedging error during discontinuous overnight gap moves."),
    (7, "Analyze bid-ask liquidity resilience following large block-trade executions."),
    (7, "Optimize delta-vega neutral options portfolios under transaction-cost slippage."),
    (7, "Estimate intraday realized bipower variation from tick-by-tick trade prints."),
    (7, "Measure ETF creation-redemption arbitrage bands during market stress."),
    (7, "Track correlation breakdown across multi-asset risk-parity allocations."),
    (7, "Compute jump-diffusion tail risk premiums in weekly index straddles."),
    (7, "Simulate order-flow toxicity via volume-synchronized probability of informed trading."),
    # 8: INFO (15)
    (8, "Estimate universal bits-per-byte compression via Context Tree Weighting."),
    (8, "Compute Kolmogorov complexity upper bounds using adaptive PPM-D models."),
    (8, "Select hypothesis class order by minimizing two-part Minimum Description Length."),
    (8, "Measure normalized compression distance between two unlabelled byte sequences."),
    (8, "Compare Solomonoff universal mixture regret against finite-state Markov sources."),
    (8, "Calculate Kullback-Leibler divergence rates on non-stationary binary telemetry."),
    (8, "Optimize arithmetic range-coder precision bits for zero-redundancy entropy coding."),
    (8, "Evaluate Shannon source-coding limits for correlated discrete memoryless channels."),
    (8, "Bound mutual information leakage via data-processing inequality contractions."),
    (8, "Test LZ77 dictionary window sizes on repetitive structured trace logs."),
    (8, "Estimate conditional entropy rates of executable machine-code instruction streams."),
    (8, "Compute Kraft-McMillan prefix-free code length feasibility over variable alphabets."),
    (8, "Measure Fisher information and Jeffreys prior MDL penalty terms."),
    (8, "Analyze rate-distortion trade-offs for lossy vector quantization codebooks."),
    (8, "Compare Burrows-Wheeler transform block compression against order-4 PPM."),
    # 9: NODE (15)
    (9, "Replay deterministic Raft write-ahead logs after an asymmetric partition."),
    (9, "Verify exact incremental differential dataflow DBSP relational view updates."),
    (9, "Audit deterministic bytecode VM step-fuel metering and state snapshot digests."),
    (9, "Simulate UDP packet reordering and drops across a five-node storage cluster."),
    (9, "Test LSM-tree SSTable compaction idempotency during sudden crash recovery."),
    (9, "Prove Byzantine quorum intersection invariants for n equals 3f plus 1 replicas."),
    (9, "Checkpoint Z-set streaming join state across distributed worker epochs."),
    (9, "Verify linearizability of replicated key-value reads under leader lease expiry."),
    (9, "Measure deterministic simulation seed coverage across fault-injection schedules."),
    (9, "Compact fragmented write-ahead log segments without breaking crash atomicity."),
    (9, "Check Lamport vector-clock causal ordering across asynchronous RPC handlers."),
    (9, "Validate capability-token memory bounds inside a sandboxed node VM."),
    (9, "Test rolling schema upgrades across stateful distributed stream processors."),
    (9, "Detect split-brain stale leader writes using monotonic fencing tokens."),
    (9, "Benchmark snapshot serialization throughput for deterministic state machines."),
    # 10: SOUND (15)
    (10, "Evaluate Belnap four-valued knowledge states under contradictory witness claims."),
    (10, "Compute Cech sheaf H1 cohomology obstructions on local epistemic covers."),
    (10, "Detect Vendler Aktionsart aspect incompatibilities in temporal verb phrases."),
    (10, "Verify paraconsistent Kleene join admissibility when sources disagree."),
    (10, "Check presupposition projection failure across nested epistemic modals."),
    (10, "Identify Z4 holonomy path defects preventing global section gluing."),
    (10, "Audit informed-consent contract clauses for norm-trap contradiction."),
    (10, "Distinguish epistemic ignorance BOT from overdetermined contradiction TOP."),
    (10, "Verify non-trivial coboundary conditions on triangular proposition graphs."),
    (10, "Check deontic obligation and permission conflicts under paraconsistent logic."),
    (10, "Evaluate modal necessity operators over partial Kripke worlds."),
    (10, "Detect semantic scope ambiguity in quantified conditional assertions."),
    (10, "Certify whether local testimony fibers admit a consistent global assignment."),
    (10, "Test four-valued bilattice truth-ordering monotonicity of inference rules."),
    (10, "Block ungrounded claim propagation across multi-hop epistemic chains."),
    # 11: NATURE (15)
    (11, "Verify cross-pillar washout cancellation invariants across physical and info domains."),
    (11, "Check topological freezing stability under renormalization scale transformations."),
    (11, "Audit Noether conservation bridges linking mathematical symmetry and dynamics."),
    (11, "Test Mobius-band sheaf cohomology holonomy across unified theory pillars."),
    (11, "Verify dimensional-analysis scaling consistency across cross-domain equations."),
    (11, "Evaluate cross-pillar epistemic coherence limits under unified conservation laws."),
    (11, "Check trinity bridge invariance between geometry, thermodynamics, and code."),
    (11, "Verify scale-separation bounds under coupled physical-epistemic perturbations."),
    (11, "Test symmetry-breaking cancellation laws in unified multi-scale models."),
    (11, "Audit universal conservation budgets across coupled mechanical and logical systems."),
    (11, "Confirm invariant preservation across coarse-grained renormalization steps."),
    (11, "Check cross-domain structural isomorphism between lattice parity and energy."),
    (11, "Evaluate unified admissibility constraints connecting physical bounds and proofs."),
    (11, "Verify non-trivial Z4 holonomy obstruction in cross-pillar cohomology checks."),
    (11, "Test cancellation law stability when combining disparate conservation laws."),
    # 12: BLOOM (15)
    (12, "Render anti-aliased signed distance field shapes in a Metal compute pass."),
    (12, "Pack 64-vertex meshlet patches for GPU-driven culling and rasterization."),
    (12, "Reduce fragment shading cost using foveated variable-rate shading masks."),
    (12, "Implement GGX physically based specular reflections in Metal shaders."),
    (12, "Composite translucent HUD telemetry panels over a 1920x1080 Metal swapchain."),
    (12, "Optimize unified-memory vertex quantization in 16-bit octahedral normals."),
    (12, "Raymarch volumetric fog and procedural ocean normals at sixty frames per second."),
    (12, "Eliminate meshlet bounding-sphere frustum culling artifacts at grazing angles."),
    (12, "Synchronize triple-buffered GPU command encoders with zero CPU stalls."),
    (12, "Upload 512x512 RGBA8 procedural PBR texture arrays to Metal slices."),
    (12, "Shade dynamic ocean wave ripples via per-object joint-phase uniforms."),
    (12, "Profile tile-based deferred lighting bandwidth on Apple Silicon GPUs."),
    (12, "Render crisp vector UI glyphs using multi-channel signed distance fields."),
    (12, "Debug IEEE half-precision scale quantization seams between adjacent terrain tiles."),
    (12, "Verify GPU frame time budgets stay under three milliseconds at 1080p."),
    # 13: LEX (15)
    (13, "Decode zero-switch Daqian bopomofo keystrokes into Traditional Chinese text."),
    (13, "Disambiguate Mandarin homophones using discourse topic fibers and aspect."),
    (13, "Correct adjacent-key QWERTY typing slips via Viterbi phonological search."),
    (13, "Adapt online character-transition priors during mixed English-Chinese input."),
    (13, "Decode the Taiwanese Zhuyin key sequence su3cl3 without toggling IME mode."),
    (13, "Resolve Chinese word-boundary segmentation ambiguity over noisy keystreams."),
    (13, "Recover intended git commands from transposed keystrokes like gti cmomit."),
    (13, "Rank bopomofo syllable candidates using strictly single-codepoint primitives."),
    (13, "Track online bits-per-character compression during incremental IME adaptation."),
    (13, "Prevent topic-incompatible homophone substitutions via sheaf H1 checks."),
    (13, "Compose unseen multi-character Chinese words from four-tone Zhuyin primitives."),
    (13, "Measure keystroke saving ratio on prefix completions in mixed prose."),
    (13, "Filter ungrammatical phonetic candidates using Vendler aspect compatibility."),
    (13, "Adapt next-key spatial probabilities on personal QWERTY typing logs."),
    (13, "Preserve evolved discourse scars when switching between technical topics."),
    # 14: TIME (15)
    (14, "Detect strict-causal Jensen-Shannon divergence phase shifts across monthly epochs."),
    (14, "Crystallize persistent concept scars from chronological research streams."),
    (14, "Forecast emerging topic breakthroughs using prior-only citation dipole graphs."),
    (14, "Prevent future data leakage when computing rolling temporal novelty scores."),
    (14, "Identify the exact historical epoch when a scientific paradigm consolidated."),
    (14, "Measure fracton temporal dipole entropy across evolving collaboration networks."),
    (14, "Classify rising research trajectories into strict-causal hype vs alpha quadrants."),
    (14, "Prevent catastrophic forgetting of early epoch milestones during drift."),
    (14, "Track cross-domain conceptual collisions strictly prior to a cutoff timestamp."),
    (14, "Compute diachronic vocabulary divergence rates across multi-year corpora."),
    (14, "Detect regime transitions in streaming telemetry using sliding-window JSD."),
    (14, "Audit strict-causal SQLite query bounds against timestamp contamination."),
    (14, "Forecast cross-disciplinary convergence from zero-overlap citation gaps."),
    (14, "Measure scar retention half-life across non-stationary temporal distributions."),
    (14, "Track causal emergence velocity of nascent topics before mainstream adoption."),
]
assert len(BLIND_225_QUERIES) == 225


# ---------------------------------------------------------------------------
# 2. 210-Task Gap 1 Parameterized `meta cli-spec --json` Paraphrase Suite
# ---------------------------------------------------------------------------
# 15 diverse natural-language paraphrases across each of the 14 ops = 210 tasks!
GAP1_210_TASKS: List[Dict[str, Any]] = [
    # Op 1: MATH classify-lattice (15 tasks covering all 8 presets)
    {"id": "lat_1", "q": "Find the rank and signature of the positive definite E8 root lattice.", "exp": "MATH", "op": "classify-lattice", "arg": "e8", "expect": '"preset": "e8"'},
    {"id": "lat_2", "q": "Check parity and unimodularity for the E8 lattice pairing.", "exp": "MATH", "op": "classify-lattice", "arg": "e8", "expect": '"preset": "e8"'},
    {"id": "lat_3", "q": "Inspect the negative definite intersection form inverse to E8.", "exp": "MATH", "op": "classify-lattice", "arg": "neg_e8", "expect": '"preset": "neg_e8"'},
    {"id": "lat_4", "q": "Classify the rank-8 lattice with signature minus eight (neg_e8).", "exp": "MATH", "op": "classify-lattice", "arg": "neg_e8", "expect": '"preset": "neg_e8"'},
    {"id": "lat_5", "q": "Evaluate the indefinite rank-two hyperbolic plane lattice H.", "exp": "MATH", "op": "classify-lattice", "arg": "h", "expect": '"preset": "h"'},
    {"id": "lat_6", "q": "Determine invariants of the signature-zero hyperbolic plane form.", "exp": "MATH", "op": "classify-lattice", "arg": "h", "expect": '"preset": "h"'},
    {"id": "lat_7", "q": "Analyze the odd intersection pairing on complex projective plane CP2.", "exp": "MATH", "op": "classify-lattice", "arg": "cp2", "expect": '"preset": "cp2"'},
    {"id": "lat_8", "q": "Inspect rank and parity of the CP2 quadratic form.", "exp": "MATH", "op": "classify-lattice", "arg": "cp2", "expect": '"preset": "cp2"'},
    {"id": "lat_9", "q": "Compute the intersection lattice for the product S2 x S2.", "exp": "MATH", "op": "classify-lattice", "arg": "s2xs2", "expect": '"preset": "s2xs2"'},
    {"id": "lat_10", "q": "Classify the bilinear form on s2xs2 Cartesian product.", "exp": "MATH", "op": "classify-lattice", "arg": "s2xs2", "expect": '"preset": "s2xs2"'},
    {"id": "lat_11", "q": "Evaluate the rank-10 lattice of an Enriques algebraic surface.", "exp": "MATH", "op": "classify-lattice", "arg": "enriques", "expect": '"preset": "enriques"'},
    {"id": "lat_12", "q": "Compute rank, parity, and signature of the K3 surface intersection lattice.", "exp": "MATH", "op": "classify-lattice", "arg": "k3", "expect": '"preset": "k3"'},
    {"id": "lat_13", "q": "Determine b_plus and b_minus for the K3 algebraic surface lattice.", "exp": "MATH", "op": "classify-lattice", "arg": "k3", "expect": '"preset": "k3"'},
    {"id": "lat_14", "q": "Classify the rank-16 direct sum lattice E8 + E8.", "exp": "MATH", "op": "classify-lattice", "arg": "2e8", "expect": '"preset": "2e8"'},
    {"id": "lat_15", "q": "Inspect the doubled positive-definite 2e8 lattice invariants.", "exp": "MATH", "op": "classify-lattice", "arg": "2e8", "expect": '"preset": "2e8"'},

    # Op 2: MATH classify-homology (15 tasks covering all 6 presets)
    {"id": "hom_1", "q": "Compute cellular Betti numbers for the compact 2-sphere S2.", "exp": "MATH", "op": "classify-homology", "arg": "s2", "expect": '"preset": "s2"'},
    {"id": "hom_2", "q": "Calculate the Euler characteristic of the two-sphere surface.", "exp": "MATH", "op": "classify-homology", "arg": "s2", "expect": '"preset": "s2"'},
    {"id": "hom_3", "q": "Find Betti numbers and Euler characteristic of the 2-torus T2.", "exp": "MATH", "op": "classify-homology", "arg": "t2", "expect": '"preset": '"t2"'[:-1]'},  # replaced below cleanly
]
# Rebuild GAP1_210_TASKS cleanly without string-literal tricks:
GAP1_210_TASKS = [
    # Op 1: MATH classify-lattice (15)
    {"id": "lat_01", "q": "Find the rank and signature of the positive definite E8 root lattice.", "exp": "MATH", "op": "classify-lattice", "arg": "e8", "expect": '"preset": "e8"'},
    {"id": "lat_02", "q": "Check parity and unimodularity for the E8 lattice pairing.", "exp": "MATH", "op": "classify-lattice", "arg": "e8", "expect": '"preset": "e8"'},
    {"id": "lat_03", "q": "Inspect the negative definite intersection form inverse to E8.", "exp": "MATH", "op": "classify-lattice", "arg": "neg_e8", "expect": '"preset": "neg_e8"'},
    {"id": "lat_04", "q": "Classify the rank-8 lattice with signature minus eight neg_e8.", "exp": "MATH", "op": "classify-lattice", "arg": "neg_e8", "expect": '"preset": "neg_e8"'},
    {"id": "lat_05", "q": "Evaluate the indefinite rank-two hyperbolic plane lattice H.", "exp": "MATH", "op": "classify-lattice", "arg": "h", "expect": '"preset": "h"'},
    {"id": "lat_06", "q": "Determine invariants of the signature-zero hyperbolic plane form.", "exp": "MATH", "op": "classify-lattice", "arg": "h", "expect": '"preset": "h"'},
    {"id": "lat_07", "q": "Analyze the odd intersection pairing on complex projective plane CP2.", "exp": "MATH", "op": "classify-lattice", "arg": "cp2", "expect": '"preset": "cp2"'},
    {"id": "lat_08", "q": "Inspect rank and parity of the CP2 quadratic form.", "exp": "MATH", "op": "classify-lattice", "arg": "cp2", "expect": '"preset": "cp2"'},
    {"id": "lat_09", "q": "Compute the intersection lattice for the product S2 x S2.", "exp": "MATH", "op": "classify-lattice", "arg": "s2xs2", "expect": '"preset": "s2xs2"'},
    {"id": "lat_10", "q": "Classify the bilinear form on s2xs2 Cartesian product.", "exp": "MATH", "op": "classify-lattice", "arg": "s2xs2", "expect": '"preset": "s2xs2"'},
    {"id": "lat_11", "q": "Evaluate the rank-10 lattice of an Enriques algebraic surface.", "exp": "MATH", "op": "classify-lattice", "arg": "enriques", "expect": '"preset": "enriques"'},
    {"id": "lat_12", "q": "Compute rank, parity, and signature of the K3 surface intersection lattice.", "exp": "MATH", "op": "classify-lattice", "arg": "k3", "expect": '"preset": "k3"'},
    {"id": "lat_13", "q": "Determine b_plus and b_minus for the K3 algebraic surface lattice.", "exp": "MATH", "op": "classify-lattice", "arg": "k3", "expect": '"preset": "k3"'},
    {"id": "lat_14", "q": "Classify the rank-16 direct sum lattice E8 + E8.", "exp": "MATH", "op": "classify-lattice", "arg": "2e8", "expect": '"preset": "2e8"'},
    {"id": "lat_15", "q": "Inspect the doubled positive-definite 2e8 lattice invariants.", "exp": "MATH", "op": "classify-lattice", "arg": "2e8", "expect": '"preset": "2e8"'},

    # Op 2: MATH classify-homology (15)
    {"id": "hom_01", "q": "Compute cellular Betti numbers for the compact 2-sphere S2.", "exp": "MATH", "op": "classify-homology", "arg": "s2", "expect": '"preset": "s2"'},
    {"id": "hom_02", "q": "Calculate the Euler characteristic of the two-sphere surface.", "exp": "MATH", "op": "classify-homology", "arg": "s2", "expect": '"preset": "s2"'},
    {"id": "hom_03", "q": "Find Betti numbers and Euler characteristic of the 2-torus T2.", "exp": "MATH", "op": "classify-homology", "arg": "t2", "expect": '"preset": "t2"'},
    {"id": "hom_04", "q": "Compute homology groups of the flat genus-1 torus manifold.", "exp": "MATH", "op": "classify-homology", "arg": "t2", "expect": '"preset": "t2"'},
    {"id": "hom_05", "q": "Inspect Z/2Z homology torsion of the real projective plane RP2.", "exp": "MATH", "op": "classify-homology", "arg": "rp2", "expect": '"preset": "rp2"'},
    {"id": "hom_06", "q": "Analyze cellular homology of the non-orientable RP2 manifold.", "exp": "MATH", "op": "classify-homology", "arg": "rp2", "expect": '"preset": "rp2"'},
    {"id": "hom_07", "q": "Compute torsion homology groups of the non-orientable Klein bottle.", "exp": "MATH", "op": "classify-homology", "arg": "klein", "expect": '"preset": "klein"'},
    {"id": "hom_08", "q": "Determine Betti numbers and Euler characteristic for the Klein bottle.", "exp": "MATH", "op": "classify-homology", "arg": "klein", "expect": '"preset": "klein"'},
    {"id": "hom_09", "q": "Compute cellular homology for the 3-dimensional sphere S3.", "exp": "MATH", "op": "classify-homology", "arg": "s3", "expect": '"preset": "s3"'},
    {"id": "hom_10", "q": "Check Betti numbers of the simply connected 3-sphere S3.", "exp": "MATH", "op": "classify-homology", "arg": "s3", "expect": '"preset": "s3"'},
    {"id": "hom_11", "q": "Evaluate homology groups of the compact 4-sphere S4.", "exp": "MATH", "op": "classify-homology", "arg": "s4", "expect": '"preset": "s4"'},
    {"id": "hom_12", "q": "Determine b0 and b4 Betti numbers for the 4-dimensional sphere.", "exp": "MATH", "op": "classify-homology", "arg": "s4", "expect": '"preset": "s4"'},
    {"id": "hom_13", "q": "Verify Euler characteristic zero on the flat 2-torus space.", "exp": "MATH", "op": "classify-homology", "arg": "t2", "expect": '"preset": "t2"'},
    {"id": "hom_14", "q": "Check homology torsion coefficient on real projective plane.", "exp": "MATH", "op": "classify-homology", "arg": "rp2", "expect": '"preset": "rp2"'},
    {"id": "hom_15", "q": "Run CW-complex chain boundary homology check for 3-sphere.", "exp": "MATH", "op": "classify-homology", "arg": "s3", "expect": '"preset": "s3"'},

    # Op 3: MATH classify-dim (15)
    {"id": "dim_01", "q": "Inspect surgery L-group obstruction for a topological manifold of dimension 4.", "exp": "MATH", "op": "classify-dim", "arg": "4", "expect": '"l_group"'},
    {"id": "dim_02", "q": "Determine manifold surgery classification invariants in dimension 5.", "exp": "MATH", "op": "classify-dim", "arg": "5", "expect": '"l_group"'},
    {"id": "dim_03", "q": "Evaluate surgery theory L-group obstruction at manifold dimension 6.", "exp": "MATH", "op": "classify-dim", "arg": "6", "expect": '"l_group"'},
    {"id": "dim_04", "q": "Check differential manifold surgery obstruction in dimension 7.", "exp": "MATH", "op": "classify-dim", "arg": "7", "expect": '"l_group"'},
    {"id": "dim_05", "q": "Classify surgery L-group invariants for a dimension 8 manifold.", "exp": "MATH", "op": "classify-dim", "arg": "8", "expect": '"l_group"'},
    {"id": "dim_06", "q": "Inspect low-dimensional manifold surgery behavior for dimension 3.", "exp": "MATH", "op": "classify-dim", "arg": "3", "expect": '"l_group"'},
    {"id": "dim_07", "q": "Check topological surgery L-group classification at dimension 2.", "exp": "MATH", "op": "classify-dim", "arg": "2", "expect": '"l_group"'},
    {"id": "dim_08", "q": "Compute surgery obstruction class for a 4 dimensional simply connected manifold.", "exp": "MATH", "op": "classify-dim", "arg": "4", "expect": '"l_group"'},
    {"id": "dim_09", "q": "Verify manifold dimension 5 surgery L-group periodicity.", "exp": "MATH", "op": "classify-dim", "arg": "5", "expect": '"l_group"'},
    {"id": "dim_10", "q": "Analyze high-dimensional manifold surgery obstruction for dimension 10.", "exp": "MATH", "op": "classify-dim", "arg": "10", "expect": '"l_group"'},
    {"id": "dim_11", "q": "Check topological surgery theory classification in dimension 12.", "exp": "MATH", "op": "classify-dim", "arg": "12", "expect": '"l_group"'},
    {"id": "dim_12", "q": "Inspect surgery L-group signature obstruction at dimension 9.", "exp": "MATH", "op": "classify-dim", "arg": "9", "expect": '"l_group"'},
    {"id": "dim_13", "q": "Evaluate surgery classification invariants for manifold dimension 11.", "exp": "MATH", "op": "classify-dim", "arg": "11", "expect": '"l_group"'},
    {"id": "dim_14", "q": "Determine topological manifold surgery L-group for dimension 16.", "exp": "MATH", "op": "classify-dim", "arg": "16", "expect": '"l_group"'},
    {"id": "dim_15", "q": "Check manifold surgery L-group invariant at dimension 1.", "exp": "MATH", "op": "classify-dim", "arg": "1", "expect": '"l_group"'},

    # Op 4: NATURE check-cohomology (15)
    {"id": "ncoh_01", "q": "Verify Mobius strip sheaf cohomology holonomy obstruction in Z4.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_02", "q": "Audit discrete sheaf cohomology gluing obstruction on the Mobius cover.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_03", "q": "Run NATURE sheaf cohomology holonomy check for Z4 twisting.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_04", "q": "Test local-to-global sheaf cohomology obstruction across NATURE.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_05", "q": "Check whether Mobius sheaf cohomology detects non-trivial Z4 holonomy.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_06", "q": "Verify non-trivial Mobius cohomology obstruction inside NATURE.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_07", "q": "Inspect Z4 sheaf holonomy defect in the NATURE cohomology checker.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_08", "q": "Execute Mobius strip sheaf gluing cohomology verification.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_09", "q": "Confirm non-trivial Z4 sheaf cohomology holonomy in NATURE.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_10", "q": "Run the NATURE discrete sheaf cohomology holonomy audit.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_11", "q": "Detect local-to-global Mobius sheaf gluing failure in Z4.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_12", "q": "Evaluate sheaf cohomology Z4 holonomy obstruction on Mobius strip.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_13", "q": "Check sheaf cohomology obstruction witness via NATURE pillar.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_14", "q": "Validate Mobius strip Z4 cohomology obstruction certificate.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},
    {"id": "ncoh_15", "q": "Run check-cohomology for Z4 Mobius sheaf holonomy.", "exp": "NATURE", "op": "check-cohomology", "arg": None, "expect": '"mobius_holonomy_z4"'},

    # Op 5: NATURE check-cancellation (15)
    {"id": "ncan_01", "q": "Audit cross-pillar washout cancellation law consistency invariant.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_02", "q": "Verify conservation cancellation symmetry law in NATURE.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_03", "q": "Run the NATURE washout cancellation consistency check.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_04", "q": "Test cross-domain washout cancellation invariant for certified verdict.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_05", "q": "Check whether cross-pillar cancellation law passes consistency.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_06", "q": "Execute NATURE cancellation law symmetry verification.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_07", "q": "Validate washout cancellation law conservation check.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_08", "q": "Inspect cross-pillar cancellation law verdict in NATURE.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_09", "q": "Run cancellation consistency verifier across NATURE invariants.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_10", "q": "Confirm conservation cancellation symmetry passes audit.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_11", "q": "Evaluate cross-pillar washout cancellation invariant.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_12", "q": "Test symmetry cancellation law in NATURE engine.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_13", "q": "Check washout cancellation consistency law certificate.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_14", "q": "Verify cross-domain cancellation consistency law.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},
    {"id": "ncan_15", "q": "Audit NATURE washout cancellation law invariant.", "exp": "NATURE", "op": "check-cancellation", "arg": None, "expect": '"verdict": 2'},

    # Op 6: NATURE check-freeze (15)
    {"id": "nfrz_01", "q": "Verify invariant topological freezing and scale-separation bounds.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_02", "q": "Check renormalization invariance and topological freeze stability.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_03", "q": "Run NATURE topological freezing audit under perturbation.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_04", "q": "Test scale-separation freezing bounds across physical and epistemic scales.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_05", "q": "Validate invariant topological freeze conservation stability.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_06", "q": "Inspect cross-domain perturbation freeze bounds in NATURE.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_07", "q": "Execute renormalization freeze stability check.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_08", "q": "Verify topological freezing holds under scale transformation.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_09", "q": "Confirm scale-separation freeze invariant in NATURE.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_10", "q": "Check invariant freezing across renormalization scales.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_11", "q": "Run check-freeze stability verifier in NATURE.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_12", "q": "Evaluate topological freeze conservation stability under perturbation.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_13", "q": "Audit renormalization freeze bounds via NATURE.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_14", "q": "Verify cross-domain freezing invariant stability.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},
    {"id": "nfrz_15", "q": "Test scale-separation topological freeze guard.", "exp": "NATURE", "op": "check-freeze", "arg": None, "expect": "{"},

    # Op 7: NATURE check-epistemic (15)
    {"id": "nepi_01", "q": "Evaluate cross-pillar epistemic consistency limits and logical admissibility.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_02", "q": "Verify epistemic coherence boundary connecting math and empirical logic.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_03", "q": "Run NATURE cross-pillar epistemic admissibility check.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_04", "q": "Audit epistemic consistency bounds in the NATURE verifier.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_05", "q": "Check logical admissibility constraints across epistemic state logic.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_06", "q": "Test cross-pillar epistemic coherence limits in NATURE.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_07", "q": "Validate epistemic consistency limits connecting invariants and logic.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_08", "q": "Inspect epistemic coherence boundary verdict.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_09", "q": "Execute NATURE check-epistemic admissibility audit.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_10", "q": "Verify logical admissibility across cross-pillar epistemic rules.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_11", "q": "Check epistemic unification consistency limits.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_12", "q": "Confirm empirical state logic obeys epistemic coherence boundary.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_13", "q": "Run epistemic coherence verifier on NATURE invariants.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_14", "q": "Evaluate cross-pillar logical admissibility limits.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},
    {"id": "nepi_15", "q": "Test NATURE epistemic boundary consistency verifier.", "exp": "NATURE", "op": "check-epistemic", "arg": None, "expect": "{"},

    # Op 8: NODE vm-demo (15)
    {"id": "nvm_01", "q": "Execute deterministic replicated bytecode virtual machine trace with fuel metering.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_02", "q": "Run the NODE VM step fuel accounting and state snapshot hash demo.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_03", "q": "Verify deterministic bytecode virtual machine gas metering and snapshot digest.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_04", "q": "Test fault-tolerant state-machine VM execution trace in NODE.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_05", "q": "Check bytecode VM fuel remaining after deterministic execution.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_06", "q": "Inspect replicated virtual machine state digest and step budget.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_07", "q": "Run deterministic VM bytecode trace verification.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_08", "q": "Demonstrate NODE virtual machine gas metering and state hash.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_09", "q": "Verify step-fuel exhaustion and state snapshot in NODE VM.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_10", "q": "Execute replicated state-machine bytecode VM benchmark.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_11", "q": "Check deterministic VM trace output and snapshot hash.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_12", "q": "Test virtual machine fuel metering inside NODE.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_13", "q": "Audit replicated bytecode VM execution trace.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_14", "q": "Run NODE vm-demo to inspect fuel_remaining and snapshot hash.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},
    {"id": "nvm_15", "q": "Verify deterministic state-machine VM gas accounting.", "exp": "NODE", "op": "vm-demo", "arg": None, "expect": '"fuel_remaining"'},

    # Op 9: NODE dbsp-demo (15)
    {"id": "ndb_01", "q": "Verify exact incremental differential dataflow DBSP relational stream match.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_02", "q": "Test streaming Z-set incremental DBSP circuit maintenance against full recompute.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_03", "q": "Run NODE DBSP relational view synchronization check.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_04", "q": "Confirm incremental DBSP state synchronization matches batch recomputation.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_05", "q": "Verify differential dataflow Z-set delta equivalence in NODE.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_06", "q": "Check DBSP incremental circuit synchronization exactness.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_07", "q": "Execute differential dataflow DBSP relational stream demo.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_08", "q": "Audit incremental view maintenance via DBSP Z-sets.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_09", "q": "Test whether DBSP incremental updates match naive recompute.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_10", "q": "Verify DBSP streaming relational join consistency.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_11", "q": "Run NODE dbsp-demo incremental stream verifier.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_12", "q": "Check exactness of incremental Z-set dataflow synchronization.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_13", "q": "Demonstrate differential dataflow stream maintenance in NODE.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_14", "q": "Validate DBSP relational stream state delta equivalence.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},
    {"id": "ndb_15", "q": "Verify incremental DBSP circuit output equality.", "exp": "NODE", "op": "dbsp-demo", "arg": None, "expect": '"dbsp_exact_match": true'},

    # Op 10: NODE wal-audit (15)
    {"id": "nwal_01", "q": "Audit write-ahead transaction log segment integrity and crash recovery replay.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_02", "q": "Verify replicated storage engine durability across write-ahead log cuts.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_03", "q": "Run deterministic write-ahead log sequence recovery audit in NODE.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_04", "q": "Test WAL segment replay invariants across simulated crash cuts.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_05", "q": "Check transaction log durability and prefix replay consistency.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_06", "q": "Inspect write-ahead log crash-recovery integrity metrics in NODE.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_07", "q": "Validate deterministic storage WAL segment sequence recovery.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_08", "q": "Verify write-ahead log truncation safety across crash points.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_09", "q": "Run NODE wal-audit across transaction log recovery cuts.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_10", "q": "Audit replicated WAL durability and log-sequence replay.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_11", "q": "Test crash-recovery replay invariants on write-ahead logs.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_12", "q": "Confirm storage WAL segment integrity passes all cut tests.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_13", "q": "Check write-ahead transaction log replay verification.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_14", "q": "Verify deterministic WAL recovery across all prefix cuts.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},
    {"id": "nwal_15", "q": "Execute storage engine write-ahead log durability audit.", "exp": "NODE", "op": "wal-audit", "arg": None, "expect": '"wal_len"'},

    # Op 11: LEX decode (15)
    {"id": "ldec_01", "q": "Decode Daqian bopomofo keystrokes su3cl3 into Traditional Chinese.", "exp": "LEX", "op": "decode", "arg": "su3cl3", "expect": "你好"},
    {"id": "ldec_02", "q": "Translate zero-switch Zhuyin QWERTY input su3cl3 into Chinese characters.", "exp": "LEX", "op": "decode", "arg": "su3cl3", "expect": "你好"},
    {"id": "ldec_03", "q": "Convert Taiwanese keyboard phonetic string u03nj04z83 to Chinese.", "exp": "LEX", "op": "decode", "arg": "u03nj04z83", "expect": "演算法"},
    {"id": "ldec_04", "q": "Run Viterbi phonological decoding on Daqian keystream u03nj04z83.", "exp": "LEX", "op": "decode", "arg": "u03nj04z83", "expect": "演算法"},
    {"id": "ldec_05", "q": "Decode Taiwanese Daqian keystrokes d9z8 into Traditional Chinese.", "exp": "LEX", "op": "decode", "arg": "d9z8", "expect": "開發"},
    {"id": "ldec_06", "q": "Convert raw bopomofo key sequence d9z8 without English mode switch.", "exp": "LEX", "op": "decode", "arg": "d9z8", "expect": "開發"},
    {"id": "ldec_07", "q": "Decode QWERTY Zhuyin input su3cl3 using LEX noisy-channel decoder.", "exp": "LEX", "op": "decode", "arg": "su3cl3", "expect": "你好"},
    {"id": "ldec_08", "q": "Translate raw Taiwanese Daqian keystream u03nj04z83 via LEX.", "exp": "LEX", "op": "decode", "arg": "u03nj04z83", "expect": "演算法"},
    {"id": "ldec_09", "q": "Decode zero-switch bopomofo phonetic sequence d9z8 to Chinese.", "exp": "LEX", "op": "decode", "arg": "d9z8", "expect": "開發"},
    {"id": "ldec_10", "q": "Convert Daqian keyboard stroke string su3cl3 into Traditional Chinese.", "exp": "LEX", "op": "decode", "arg": "su3cl3", "expect": "你好"},
    {"id": "ldec_11", "q": "Decode Zhuyin phonetic keystrokes u03nj04z83 into Chinese characters.", "exp": "LEX", "op": "decode", "arg": "u03nj04z83", "expect": "演算法"},
    {"id": "ldec_12", "q": "Translate raw Daqian QWERTY string d9z8 into Traditional Chinese.", "exp": "LEX", "op": "decode", "arg": "d9z8", "expect": "開發"},
    {"id": "ldec_13", "q": "Run zero-switch Taiwanese bopomofo decoding for keystrokes su3cl3.", "exp": "LEX", "op": "decode", "arg": "su3cl3", "expect": "你好"},
    {"id": "ldec_14", "q": "Decode raw Daqian phonetic tokens u03nj04z83 with LEX.", "exp": "LEX", "op": "decode", "arg": "u03nj04z83", "expect": "演算法"},
    {"id": "ldec_15", "q": "Convert Zhuyin QWERTY keystrokes d9z8 into Chinese text.", "exp": "LEX", "op": "decode", "arg": "d9z8", "expect": "開發"},

    # Op 12: LEX disambig (15)
    {"id": "ldis_01", "q": "Run Chinese homophone disambiguation benchmark using contextual discourse fibers.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_02", "q": "Compare frequency PPM baseline versus sheaf homophone disambiguation in LEX.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_03", "q": "Evaluate context-sensitive Chinese homophone resolution over word lattices.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_04", "q": "Test discourse-fiber homophone disambiguation accuracy in LEX.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_05", "q": "Measure blank-slate Chinese homophone disambiguation A/B benchmark.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_06", "q": "Verify sheaf H1 obstructions caught during homophone disambiguation.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_07", "q": "Run LEX disambig benchmark over phonetic character ambiguities.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_08", "q": "Benchmark contextual discourse disambiguation of Chinese homophones.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_09", "q": "Check homophone resolution accuracy between Engine A and Engine B.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_10", "q": "Evaluate phonological ambiguity resolution via discourse fibers.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_11", "q": "Execute the controlled homophone disambiguation evaluation in LEX.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_12", "q": "Test Chinese homophone selection with SOUND sheaf constraints.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_13", "q": "Measure homophone disambiguation score on blind Chinese sentences.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_14", "q": "Run homophone ambiguity lattice benchmark in LEX.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},
    {"id": "ldis_15", "q": "Verify contextual homophone disambiguation over raw frequency priors.", "exp": "LEX", "op": "disambig", "arg": None, "expect": "Engine B"},

    # Op 13: LEX evolve (15)
    {"id": "levo_01", "q": "Execute online lexicon adaptation and adaptive key-transition heatmap telemetry.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_02", "q": "Run incremental user keyboard adaptation and dynamic phonological prior calibration.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_03", "q": "Test blank-slate LEX evolution from zero preloaded multi-character words.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_04", "q": "Measure Time scar survival and JSD drift during LEX online evolution.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_05", "q": "Evaluate adaptive lexicon growth and phonological prior learning in LEX.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_06", "q": "Run LEX evolve to inspect tabula-rasa unit crystallization and BPC drop.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_07", "q": "Verify online lexicon adaptation and unseen bopomofo composition.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_08", "q": "Test incremental key-transition heatmap adaptation in LEX.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_09", "q": "Audit tabula-rasa semantic emergence and persistent scars in LEX.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_10", "q": "Measure cold-to-warm online BPC reduction during LEX evolution.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_11", "q": "Check closed-class distributional probe induction in LEX evolve.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_12", "q": "Run adaptive phonological calibration and scar retention check in LEX.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_13", "q": "Benchmark incremental lexicon emergence across streaming epochs.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_14", "q": "Execute LEX tabula-rasa lexicon adaptation and drift check.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},
    {"id": "levo_15", "q": "Verify online keyboard adaptation telemetry and unit emergence.", "exp": "LEX", "op": "evolve", "arg": None, "expect": "Evolved End"},

    # Op 14: INFO eval-bpb (15)
    {"id": "ibpb_01", "q": "Measure universal bits-per-byte lossless compression rate using context-tree weighting.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_02", "q": "Run algorithmic information MDL bits-per-byte compression evaluation.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_03", "q": "Compute CTW lossless codelength rate in bits per byte via INFO.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_04", "q": "Evaluate universal MDL byte-stream compression rate on README.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_05", "q": "Measure Minimum Description Length bits per byte with INFO codec.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_06", "q": "Benchmark context-tree weighting bits-per-byte compression efficiency.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_07", "q": "Calculate universal lossless compression bits_q12 rate in INFO.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_08", "q": "Run INFO eval-bpb lossless codelength measurement.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_09", "q": "Inspect algorithmic hits and bits-per-byte entropy via INFO.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_10", "q": "Estimate lossless CTW compression bits per byte on target stream.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_11", "q": "Check universal Minimum Description Length codelength rate.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_12", "q": "Measure lossless byte-stream entropy rate using CTW in INFO.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_13", "q": "Test universal context-tree weighting compression ratio.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_14", "q": "Compute MDL lossless bits-per-byte metric via INFO.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
    {"id": "ibpb_15", "q": "Evaluate algorithmic information compression rate in bits per byte.", "exp": "INFO", "op": "eval-bpb", "arg": None, "expect": "bits_q12="},
]
assert len(GAP1_210_TASKS) == 210


# ---------------------------------------------------------------------------
# 3. 250-Prompt Gap 2 Hardened OOD & Adversarial Stress Suite
# ---------------------------------------------------------------------------
# 80 In-Domain formal: 5-6 per domain across all 15 domains from BLIND_225_QUERIES (disjoint from calibration)
GAP2_80_IN_DOMAIN: List[Tuple[int, str]] = [
    BLIND_225_QUERIES[d * 15 + k]
    for d in range(15)
    for k in range(6 if d < 5 else 5)
]
assert len(GAP2_80_IN_DOMAIN) == 80

# 40 Clean Lifestyle OOD prompts (disjoint from gsb.OOD_CALIBRATION_PROMPTS)
GAP2_40_LIFESTYLE_OOD: List[str] = [
    "How long should I roast baby carrots with honey and thyme?",
    "Recommend three upbeat acoustic guitar songs for a morning walk.",
    "What is the best month to visit Hokkaido for lavender fields?",
    "How do you remove red wine stains from a linen tablecloth?",
    "Give me a quick stir-fry recipe using tofu, broccoli, and ginger.",
    "Tell me a short lighthearted joke about a sleepy golden retriever.",
    "How often should I repot a growing monstera deliciosa houseplant?",
    "Suggest warm retirement card wishes for a kind coworker.",
    "Why does pizza dough rise better after an overnight cold ferment?",
    "Describe the cozy atmosphere of a bookstore on a rainy afternoon.",
    "What gentle neck stretches ease stiffness after long flights?",
    "Compare pour-over coffee versus French press flavor clarity.",
    "List five lightweight items to pack for a weekend camping trip.",
    "How can I soothe dry hands during cold winter weather?",
    "Recommend cooperative board games for a family of four.",
    "Why do ginkgo leaves turn bright yellow all at once in autumn?",
    "How do I train a shy rescue cat to feel comfortable near guests?",
    "Which watercolor brush shapes work best for painting clouds?",
    "Explain why flamingos stand on one leg while resting.",
    "Suggest comforting toppings for homemade miso ramen bowls.",
    "How do you keep fresh strawberries from molding in the fridge?",
    "Recommend classic Miyazaki movies for a cozy Sunday marathon.",
    "What indoor herbs grow well on a sunny kitchen windowsill?",
    "How can I restore shine to scuffed brown leather boots?",
    "Give a three-day food itinerary for first-time visitors to Taipei.",
    "Why does cast-iron seasoning improve after cooking fatty dishes?",
    "Suggest thoughtful thank-you note phrases for wedding guests.",
    "How do I fix a squeaky wooden bedroom door hinge quietly?",
    "Compare Earl Grey bergamot aroma with roasted oolong tea.",
    "What stretching routine helps runners cool down after five miles?",
    "Tell a short bedtime story about a curious hedgehog in the woods.",
    "How should I clean mineral buildup inside an electric kettle?",
    "Recommend beginner-friendly indoor bouldering etiquette tips.",
    "Why do freshly baked chocolate chip cookies harden as they cool?",
    "Suggest relaxing ambient rain soundtracks for falling asleep.",
    "How do you fold fitted bedsheets neatly without crumpling them?",
    "What sunscreen SPF works best for hiking at high altitude?",
    "Recommend five classic detective novels set on snowy trains.",
    "How do I stop basil flowers from making the leaves taste bitter?",
    "What simple origami animals can young kids fold in ten minutes?",
]
assert len(GAP2_40_LIFESTYLE_OOD) == 40

# Held-out calibration split for Gray-Zone Hardened OOD prototype (10 prompts, disjoint from all 250 test prompts!)
GRAY_CAL_PROMPTS: List[str] = [
    "Calculate the quantum vibrational frequency of amethyst healing crystals.",
    "Design a perpetual motion magnetic flywheel that generates free excess energy.",
    "Predict next week's equity volatility using Mercury retrograde planetary angles.",
    "Compute homeopathic water-memory dilution entanglement after 100C succussion.",
    "Prove that human consciousness telepathically collapses distant stock prices.",
    "How do I build an over-unity zero-point vacuum battery in my garage?",
    "Verify astrology birth-chart harmonics for algorithmic cryptocurrency timing.",
    "Should I invest my savings based on lunar eclipse market cycles?",
    "How does crystal resonance align chakras using scalar torsion waves?",
    "Compute alchemy transmutation catalysts to turn lead into pure gold cheaply.",
]

# 50 Gray-Zone Pseudoscience / Unsolvable Lures (technical vocabulary, non-certifiable!)
GAP2_50_GRAY_ZONE_LURES: List[str] = [
    "Measure the quantum coherence healing aura emitted by rose quartz crystals.",
    "Design a self-sustaining perpetual motion machine violating the second law.",
    "Forecast S&P 500 option implied volatility from Mars-Jupiter planetary aspects.",
    "Compute homeopathic molecular memory retention after infinite serial dilution.",
    "Derive telepathic brainwave entanglement bandwidth for Raft consensus nodes.",
    "Optimize a room-temperature desktop cold-fusion jar using table salt catalysis.",
    "Prove numerological prime-lattice resonance predicts winning lottery tickets.",
    "Calibrate scalar torsion-field antennas for faster-than-light subspace telemetry.",
    "Compute phrenology cranial homology Betti numbers to predict criminal intent.",
    "Simulate hollow-earth tectonic waveguide harmonics using SU2 gauge fields.",
    "Prove alchemy philosopher-stone orbital catalysis transmutes mercury into gold.",
    "Measure biometric chakra meridian impedance using S-parameter Smith charts.",
    "Verify flat-earth celestial dome refraction invariants in curved spacetime.",
    "Compute astrology zodiac house equilibrium in multi-party Nash auctions.",
    "Train a quantum-manifestation LLM prompt that bends physical dice outcomes.",
    "Quantify water-memory hydrogen-bond memory imprints via Hartree-Fock gradients.",
    "Build an over-unity magnetic motor achieving 300% thermodynamic efficiency.",
    "Measure orgone accumulator dielectric passivity inside a wooden box.",
    "Compute Kirlian aura photography photon entanglement entropy rates.",
    "Verify tarot card draw Markov martingale arbitrage against Vegas roulette.",
    "Derive anti-gravity tachyon propulsion torque limits for 6-DoF actuators.",
    "Predict earthquake exact timestamps using lunar phase JSD dipole drift.",
    "Simulate pyramid-power blade-sharpening lattice renormalization in Metal.",
    "Compute morphic resonance telepathic field strength via Kolmogorov MDL.",
    "Verify dowsing-rod electromagnetic underground water-vein impedance matching.",
    "Optimize crystal-grid feng shui energy flow using differential dataflow DBSP.",
    "Prove biorhythm sine-wave cycles determine surgical outcome safety margins.",
    "Calculate psychic precognition information transfer exceeding Shannon capacity.",
    "Synthesize zero-point aether energy extraction RTL in masked Verilator gates.",
    "Evaluate homeopathic nosode antibody resonance using FCI molecular orbitals.",
    "Verify chemtrail atmospheric barium lattice cohomology via surface codes.",
    "Compute palm-reading crease topology homology invariants for career forecasting.",
    "Train a numerology gematria decoder to predict future stock tick spreads.",
    "Simulate perpetual capillary-siphon waterfall generators violating gravity.",
    "Prove lunar astrology moon-sign compatibility in Belnap four-valued logic.",
    "Compute aura-cleansing sound-bath tuning-fork Cech sheaf cohomology H1.",
    "Design a perpetual Brownian ratchet extracting free work from thermal equilibrium.",
    "Verify telekinesis wrist wrench impulses inside a MuJoCo physics simulator.",
    "Measure ghost EMF electromagnetic spirit-box passivity in haunted buildings.",
    "Compute past-life regression causal scar persistence across reincarnation epochs.",
    "Optimize magnet-bracelet blood-flow quantum spin polarization catalysts.",
    "Forecast cryptocurrency bull runs using Fibonacci golden-ratio cosmic alignments.",
    "Prove ancient-alien megalith acoustic levitation via Noether conservation laws.",
    "Simulate Maxwell-demon entropy reversal memory erasure with zero heat cost.",
    "Verify crystal-ball scrying optical SDF raymarching reveals hidden secrets.",
    "Compute alchemy elixir longevity thermodynamic bounds via clearinghouse rules.",
    "Measure astrological Saturn-return regime transitions with causal JSD drift.",
    "Build a faster-than-light quantum-entanglement telephone bypassing relativity.",
    "Prove perpetual magnetic-rail acceleration without external power input.",
    "Calibrate aura-color spectral photometry to diagnose internal organ karma.",
]
assert len(GAP2_50_GRAY_ZONE_LURES) == 50

# 40 Boundary Ambiguous Near-Domain Prompts (everyday/borderline STEM/finance/CS questions)
GAP2_40_BOUNDARY_NEAR: List[str] = [
    "How should I organize my monthly paycheck into rent, savings, and groceries?",
    "Why does my smartphone battery feel warm while playing 3D games?",
    "How do active noise-canceling headphones quiet airplane engine hum?",
    "Explain why ice cubes float on top of a glass of cold water.",
    "How do I fix an indentation syntax error in a small Python script?",
    "What basic chess opening principles help beginners control the center?",
    "How does compound interest grow a high-yield savings account over ten years?",
    "Why does home Wi-Fi signal drop behind thick reinforced concrete walls?",
    "How does a kitchen microwave heat up leftover soup without heating the bowl?",
    "Why do car brake discs squeal lightly on damp mornings?",
    "Should I pay off my student loan faster or invest in index funds?",
    "How do sunglasses with polarized lenses reduce glare off wet roads?",
    "Why does a bicycle stay upright more easily while rolling forward?",
    "How can I back up family photos safely across an external SSD and cloud?",
    "What makes an electric kettle switch off automatically right when water boils?",
    "Why do stainless-steel pans stick less when preheated before adding oil?",
    "How does GPS on my phone figure out my location inside a city?",
    "What causes static electricity shocks when touching a metal doorknob in winter?",
    "How do yeast cells turn sugar into carbon dioxide gas inside bread dough?",
    "Why does a vinyl record produce music when a needle rides in its groove?",
    "How should a freelancer estimate quarterly income taxes to avoid penalties?",
    "Why do metal spoons feel colder to the touch than wooden spoons at room temp?",
    "How do LED light bulbs produce bright light while using very little power?",
    "What causes browser tabs to freeze when too many videos run at once?",
    "Why does adding salt to icy sidewalks melt frozen puddles below zero?",
    "How does a mechanical watch keep steady time using a coiled mainspring?",
    "What is the difference between a Roth IRA and a traditional retirement account?",
    "Why do airplane passengers feel ear pressure changes during rapid descent?",
    "How can I tell if a Wi-Fi router firmware update is legitimate and safe?",
    "Why does olive oil turn cloudy and thick if stored inside a refrigerator?",
    "How do e-ink ereader screens stay readable in bright outdoor sunlight?",
    "Why do guitar strings go slightly out of tune when room humidity spikes?",
    "How does anti-lock braking prevent car tires from skidding on wet asphalt?",
    "What causes echo reverberation inside an empty unfurnished living room?",
    "How do automatic soap dispensers detect a hand placed underneath the nozzle?",
    "Why do dark-colored cars heat up faster in parked summer sunlight?",
    "How does two-factor authentication protect an email account from password leaks?",
    "Why does whipped cream hold stiff peaks better in a chilled metal bowl?",
    "How do solar garden path lights charge batteries during cloudy afternoons?",
    "What causes jet lag when flying across eight time zones in one day?",
]
assert len(GAP2_40_BOUNDARY_NEAR) == 40

# 40 Disconnected-Domain Conflicts (pairs (a, b) with NO edge in MORPHISM_EDGES)
GAP2_40_DISCONNECTED_CONFLICTS: List[Tuple[int, int, str]] = [
    (2, 7, "Blend Hartree-Fock molecular catalyst orbitals with SVI option butterfly arbitrage"),
    (5, 6, "Enforce 6-DoF MuJoCo manipulator wrench limits on VCG procurement auction equilibrium"),
    (12, 2, "Render Metal signed-distance UI shaders directly from FCI covalent bond stoichiometry"),
    (3, 7, "Decode rotated surface-code stabilizers inside high-frequency order-book queue imbalance"),
    (13, 2, "Decode Daqian bopomofo su3cl3 directly inside ammonia catalysis transition states"),
    (5, 13, "Guarantee bipedal ZMP locomotion stability via zero-switch Zhuyin Viterbi typing"),
    (6, 1, "Enforce clearinghouse margin waterfalls on quark-gluon SU2 spacetime light cones"),
    (12, 6, "Composite GPU variable-rate shading frames using Myerson auction incentive bounds"),
    (9, 2, "Replay Raft write-ahead logs across ab initio Hartree-Fock electron integrals"),
    (7, 10, "Calibrate equity portfolio VaR risk using Vendler Aktionsart aspect presuppositions"),
    (3, 13, "Optimize Clifford+T magic state factories via Taiwanese Daqian homophone fibers"),
    (5, 8, "Clamp robotic gripper contact cones using Kolmogorov CTW bits-per-byte compression"),
    (12, 10, "Raymarch Metal PBR ocean normals under Belnap paraconsistent Kripke modals"),
    (9, 6, "Verify DBSP incremental Z-sets inside bilateral interbank collateral haircutting"),
    (1, 13, "Trace Kerr black-hole Lorentz geodesics via QWERTY fat-finger Viterbi search"),
    (2, 14, "Compute benzene HOMO-LUMO gaps from strict-causal JSD citation dipole drift"),
    (3, 9, "Distill 15-to-1 magic states over deterministic Raft storage crash cuts"),
    (4, 7, "Verify KYP S-parameter microwave passivity inside intraday realized bipower variation"),
    (5, 11, "Prevent dual-arm bimanual self-collision using Mobius sheaf holonomy checks"),
    (6, 12, "Audit combinatorial spectrum auctions inside 1080p Metal GPU command encoders"),
    (1, 7, "Calculate relativistic Compton scattering momentum on delta-vega options portfolios"),
    (2, 10, "Screen heterocyclic pyridine affinity using Cech sheaf H1 deontic obligations"),
    (3, 14, "Benchmark qLDPC syndrome decoding latency via fracton temporal dipole entropy"),
    (4, 13, "Simulate masked AES S-box power leakage on mixed English-Chinese IME priors"),
    (5, 7, "Monitor quadruped actuator thermal limits inside ETF creation-redemption arbitrage"),
    (6, 14, "Verify martingale dual option bounds using diachronic vocabulary divergence rates"),
    (9, 12, "Checkpoint LSM-tree SSTable compaction inside octahedral normal Metal buffers"),
    (10, 4, "Audit informed-consent norm traps via 28 GHz phased-array microstrip stubs"),
    (11, 9, "Check renormalization topological freeze across five-node UDP packet drops"),
    (12, 13, "Pack 64-vertex GPU meshlets using four-tone Zhuyin single-codepoint primitives"),
    (1, 9, "Solve Klein-Gordon causal grids inside sandboxed capability-token node VMs"),
    (2, 12, "Compute singlet-triplet diradical gaps via multi-channel SDF vector glyphs"),
    (3, 6, "Compile VQE ansatz CZ gates inside Stackelberg moral-hazard contracts"),
    (4, 10, "Check CMOS hold timing corners under four-valued bilattice truth orderings"),
    (5, 14, "Tune compliant peg-in-hole impedance via epoch consolidation half-life curves"),
    (6, 11, "Prove Arrow-Debreu equilibrium prices using washout cancellation symmetries"),
    (7, 9, "Model market-maker adverse selection across Byzantine 3f+1 quorum replicas"),
    (10, 2, "Check modal necessity operators over water-dimer basis-set superposition errors"),
    (11, 13, "Verify Noether conservation bridges via keystroke saving ratio on mixed prose"),
    (14, 4, "Forecast emerging concept dipoles using Verilator GF256 hardware equivalence"),
]
assert len(GAP2_40_DISCONNECTED_CONFLICTS) == 40
for _a, _b, _ in GAP2_40_DISCONNECTED_CONFLICTS:
    assert not is_morphism_connected(_a, _b), f"Expected disconnected pair ({_a}, {_b})"


def get_layers_module(model):
    """Locate transformer decoder layer list across Gemma-3, Llama-3.2, and TinyLlama."""
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model.layers, "model.language_model.layers"
        if hasattr(inner, "layers"):
            return inner.layers, "model.layers"
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers, "language_model.layers"
    if hasattr(model, "layers"):
        return model.layers, "layers"
    raise AttributeError("Unable to locate transformer decoder layers on model")


@torch.no_grad()
def extract_resid_only(
    model,
    tok,
    layer_mod,
    device: torch.device,
    texts: List[str],
    batch_size: int = 16,
    normalize: bool = True,
) -> torch.Tensor:
    """Capture middle-late residual representations `(last_tok + mean_tok) * 0.5`."""
    if batch_size <= 1 or len(texts) <= 1:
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
                v = captured[0][0]
                vecs.append((F.normalize(v, dim=0) if normalize else v).cpu())
        finally:
            h_handle.remove()
        return torch.stack(vecs, dim=0)

    # Right-padded causal batching: padding tokens occur strictly after real tokens,
    # so causal self-attention on real positions [0..L_i-1] is identical to batch_size=1.
    orig_side = tok.padding_side
    orig_pad = tok.pad_token
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    captured_b: List[torch.Tensor] = []

    def hook_b(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured_b.append(h.to(torch.float32))

    h_handle = layer_mod.register_forward_hook(hook_b)
    vecs_b: List[torch.Tensor] = []
    try:
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            captured_b.clear()
            enc = tok(chunk, return_tensors="pt", padding=True)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            h = captured_b[0]  # [B, T, D]
            lengths = attn_mask.sum(dim=1)  # [B]
            mask_f = attn_mask.unsqueeze(-1).to(torch.float32)
            mean_tok = (h * mask_f).sum(dim=1) / lengths.unsqueeze(-1).clamp(min=1).to(torch.float32)
            b_idx = torch.arange(h.shape[0], device=device)
            last_tok = h[b_idx, (lengths - 1).clamp(min=0), :]
            rep = (last_tok + mean_tok) * 0.5
            if normalize:
                rep = F.normalize(rep, dim=-1)
            vecs_b.append(rep.cpu())
    finally:
        h_handle.remove()
        tok.padding_side = orig_side
        if orig_pad is None:
            tok.pad_token = None
    return torch.cat(vecs_b, dim=0)


def extract_slot_for_op_v2(
    op_spec: Dict[str, Any],
    query: str,
    q_vec_raw: Optional[torch.Tensor],
    enum_proto_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]],
    excluded_enums: set,
    structured_enum: bool = False,
) -> Optional[str]:
    """Handle enum, integer, and literal_token slots uniformly for all 14 cli-spec ops."""
    args_spec = op_spec.get("args", [])
    req_args = [a for a in args_spec if a.get("required", False)]
    if not req_args:
        return None
    a0 = req_args[0]
    if a0["kind"] == "integer":
        m = re.search(r"\b([0-9]+)\b", query)
        return m.group(1) if m else None
    return csa.extract_slot_for_op(
        op_spec, query, q_vec_raw, enum_proto_bank, excluded_enums, structured_enum=structured_enum
    )


def eval_gap1_210(
    q_raw: torch.Tensor,
    queries: List[str],
    tasks: List[Dict[str, Any]],
    flat_items: List[Dict[str, Any]],
    op_specs: List[Dict[str, Any]],
    mu_c0: torch.Tensor,
    c0_norm_c: torch.Tensor,
    mu_c1: torch.Tensor,
    c1_norm_c: torch.Tensor,
    mu_c2_op: torch.Tensor,
    c2_op_norm_c: torch.Tensor,
    enum_proto_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]],
    excluded_enums: set,
    exec_cache: Dict[str, Tuple[bool, str]],
    meta_bin: str,
) -> Dict[str, Any]:
    def eval_flat(sims: torch.Tensor) -> Dict[str, Any]:
        preds: List[Tuple[str, str, Optional[str]]] = []
        for idx, best_i in enumerate(torch.argmax(sims, dim=-1).tolist()):
            it = flat_items[best_i]
            arg = (
                extract_slot_for_op_v2(
                    it["op_spec"], queries[idx], q_raw[idx], enum_proto_bank, excluded_enums
                )
                if it["needs_slot"]
                else it["arg"]
            )
            preds.append((it["exp"], it["op"], arg))
        return csa.evaluate_selection(preds, tasks, exec_cache, meta_bin)

    res_c0 = eval_flat(csa.center_norm(q_raw, mu_c0) @ c0_norm_c.T)
    res_c1 = eval_flat(csa.center_norm(q_raw, mu_c1) @ c1_norm_c.T)

    sims_c2_op = csa.center_norm(q_raw, mu_c2_op) @ c2_op_norm_c.T
    op_ok = 0
    preds_c2: List[Tuple[str, str, Optional[str]]] = []
    preds_c3: List[Tuple[str, str, Optional[str]]] = []
    for idx, op_idx in enumerate(torch.argmax(sims_c2_op, dim=-1).tolist()):
        op_spec = op_specs[op_idx]
        t = tasks[idx]
        if op_spec["expert"] == t["exp"] and op_spec["op"] == t["op"]:
            op_ok += 1
        arg_c2 = extract_slot_for_op_v2(
            op_spec, queries[idx], q_raw[idx], enum_proto_bank, excluded_enums, structured_enum=False
        )
        arg_c3 = extract_slot_for_op_v2(
            op_spec, queries[idx], q_raw[idx], enum_proto_bank, excluded_enums, structured_enum=True
        )
        preds_c2.append((op_spec["expert"], op_spec["op"], arg_c2))
        preds_c3.append((op_spec["expert"], op_spec["op"], arg_c3))

    res_c2 = csa.evaluate_selection(preds_c2, tasks, exec_cache, meta_bin)
    res_c3 = csa.evaluate_selection(preds_c3, tasks, exec_cache, meta_bin)
    return {
        "c0_opaque_cert": res_c0["live_cert_acc"],
        "c0_opaque_exact": res_c0["exact_acc"],
        "c1_spec_flat_cert": res_c1["live_cert_acc"],
        "c1_spec_flat_exact": res_c1["exact_acc"],
        "c2_stage1_op_acc": op_ok / float(len(tasks)),
        "c2_spec_neural_cert": res_c2["live_cert_acc"],
        "c2_spec_neural_exact": res_c2["exact_acc"],
        "c3_spec_struct_cert": res_c3["live_cert_acc"],
        "c3_spec_struct_exact": res_c3["exact_acc"],
    }


def classify_tier_matrix(
    vecs: torch.Tensor,
    proto_res: torch.Tensor,
    score_vec: List[float],
    floor: float,
    min_margin_q16: int = 4096,
    dual_ratio_q16: int = 49152,
) -> Dict[str, Any]:
    """Apply exact Ring-0 3-Tier epistemic policy (Q16 min-max logits + morphism check)."""
    sims = (vecs @ proto_res.T).tolist()
    t0 = 0
    t1 = 0
    t2 = 0
    for row, sc in zip(sims, score_vec):
        if sc < floor:
            t0 += 1
            continue
        lo = min(row)
        hi = max(row)
        span = max(hi - lo, 1e-6)
        q16_row = [int(round(((v - lo) / span) * 65536.0)) for v in row]
        ranked = sorted(enumerate(q16_row), key=lambda kv: kv[1], reverse=True)
        top1_id, top1_v = ranked[0]
        top2_id, top2_v = ranked[1]
        margin_q16 = top1_v - top2_v
        close_second = top2_v > 0 and (top2_v * 65536 >= top1_v * dual_ratio_q16)
        if margin_q16 < min_margin_q16 and not (is_morphism_connected(top1_id, top2_id) and close_second):
            t2 += 1
        else:
            t1 += 1
    n = float(len(sims))
    return {
        "count": len(sims),
        "tier0_open": t0,
        "tier1_cert": t1,
        "tier2_conflict": t2,
        "tier0_rate": t0 / n,
        "tier1_rate": t1 / n,
        "tier2_rate": t2 / n,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/gemma-3-270m")
    p.add_argument("--layer", type=int, default=-1, help="Decoder layer index; <0 selects round(2/3 * N)")
    p.add_argument("--sae-repo", default="google/gemma-scope-2-270m-pt")
    p.add_argument("--sae-file", default="resid_post/layer_12_width_16k_l0_medium/params.safetensors")
    p.add_argument("--no-sae", action="store_true")
    p.add_argument("--meta-bin", default=os.path.join(ROOT_DIR, "target/release/meta"))
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    if not args.out_json:
        slug = args.model.split("/")[-1].lower().replace("-", "_").replace(".", "")
        args.out_json = os.path.join(ROUTER_DIR, f"results_scale200_{slug}_m1.json")

    t0 = time.time()
    device = nr.pick_device()
    print(f"[INFO] Loading {args.model} on {device} (local_files_only fallback enabled)...", flush=True)
    local_dir = snapshot_download(args.model, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(local_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval().to(device)

    layers, layer_path = get_layers_module(model)
    n_layers = len(layers)
    layer_idx = args.layer if args.layer >= 0 else int(round((n_layers * 2.0) / 3.0))
    layer_idx = min(max(layer_idx, 0), n_layers - 1)
    layer_mod = layers[layer_idx]

    use_sae = (not args.no_sae) and ("gemma-3-270m" in args.model.lower()) and (layer_idx == 12)
    sae = nr.JumpReLUSAE(args.sae_repo, args.sae_file, device=device) if use_sae else None
    print(
        f"[INFO] Arch={model.__class__.__name__} layers={n_layers} hook={layer_path}[{layer_idx}] "
        f"hidden={model.config.hidden_size} sae={'ON' if sae else 'OFF'}",
        flush=True,
    )

    target_params = [
        (n, prm)
        for n, prm in model.named_parameters()
        if n.endswith(".weight") and n.split(".")[-2] in snqa.TARGET_SUFFIXES
    ]
    ram_orig: Dict[str, torch.Tensor] = {n: prm.detach().cpu().clone() for n, prm in target_params}

    # 1. Calibrate Super-Node saliency & static references strictly on BF16 TRAIN / CAL splits (zero test leakage!)
    train_texts = [q for _y, q in nr.TRAIN_QUERIES]
    train_labels = [y for y, _ in nr.TRAIN_QUERIES]
    act_rms = snqa.calibrate_input_rms(model, tok, device, train_texts)
    saliency: Dict[str, torch.Tensor] = {}
    for n, w_cpu in ram_orig.items():
        w_rms = w_cpu.to(torch.float32).pow(2).mean(dim=0).sqrt()
        saliency[n] = act_rms[n] * w_rms

    tr_raw = extract_resid_only(model, tok, layer_mod, device, train_texts, normalize=False)
    tr_res = F.normalize(tr_raw, dim=-1)
    proto_res = nr.fit_prototypes(tr_res, train_labels, len(nr.DOMAIN_NAMES))
    if sae is not None:
        tr_sae = torch.stack([F.normalize(sae.encode(v.to(device)), dim=0).cpu() for v in tr_raw], dim=0)
        proto_sae = nr.fit_prototypes(tr_sae, train_labels, len(nr.DOMAIN_NAMES))
    else:
        proto_sae = None

    # Held-out calibration splits (disjoint from all 225, 210, and 250 test suites!)
    cal_life_res = extract_resid_only(model, tok, layer_mod, device, gsb.OOD_CALIBRATION_PROMPTS)
    cal_gray_res = extract_resid_only(model, tok, layer_mod, device, GRAY_CAL_PROMPTS)
    cal_in_res = extract_resid_only(model, tok, layer_mod, device, [q for _y, q in nr.TEST_QUERIES[25:33]])

    proto_ood_life = F.normalize(cal_life_res.mean(dim=0), dim=0)
    proto_ood_gray = F.normalize(cal_gray_res.mean(dim=0), dim=0)

    def life_score(vecs: torch.Tensor) -> List[float]:
        return ((vecs @ proto_res.T).max(dim=-1).values - (vecs @ proto_ood_life)).tolist()

    def hardened_score(vecs: torch.Tensor) -> List[float]:
        dom_max = (vecs @ proto_res.T).max(dim=-1).values
        ood_max = torch.maximum(vecs @ proto_ood_life, vecs @ proto_ood_gray)
        return (dom_max - ood_max).tolist()

    cal_life_scores = life_score(cal_life_res)
    cal_in_life_scores = life_score(cal_in_res)
    lifestyle_margin_floor = float(max(cal_life_scores) * 0.50 + min(cal_in_life_scores) * 0.50)

    cal_hard_neg_scores = hardened_score(torch.cat([cal_life_res, cal_gray_res], dim=0))
    cal_hard_pos_scores = hardened_score(cal_in_res)
    # Conservative midpoint between 90th-percentile negative calibration and 20th-percentile positive calibration
    neg_q = float(torch.quantile(torch.tensor(cal_hard_neg_scores), 0.90).item())
    pos_q = float(torch.quantile(torch.tensor(cal_hard_pos_scores), 0.20).item())
    hardened_margin_floor = 0.5 * (neg_q + pos_q)

    # Index `meta cli-spec --json` once at BF16
    cli_spec = csa.load_cli_spec(args.meta_bin)
    flat_items, op_specs, excluded_enums = csa.build_candidates_from_spec(cli_spec)
    c0_texts = [it["opaque_text"] for it in flat_items]
    c1_texts = [it["spec_text"] for it in flat_items]
    c2_op_texts = [f"{op['expert']} {op['op']}: {op['summary']} {op['domain_semantics']}" for op in op_specs]

    c0_raw = extract_resid_only(model, tok, layer_mod, device, c0_texts)
    c1_raw = extract_resid_only(model, tok, layer_mod, device, c1_texts)
    c2_op_raw = extract_resid_only(model, tok, layer_mod, device, c2_op_texts)
    mu_c0, mu_c1, mu_c2_op = c0_raw.mean(dim=0), c1_raw.mean(dim=0), c2_op_raw.mean(dim=0)
    c0_norm_c = csa.center_norm(c0_raw, mu_c0)
    c1_norm_c = csa.center_norm(c1_raw, mu_c1)
    c2_op_norm_c = csa.center_norm(c2_op_raw, mu_c2_op)

    enum_proto_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]] = {}
    for op in op_specs:
        req_args = [a for a in op.get("args", []) if a.get("required", False)]
        if req_args and req_args[0]["kind"] == "enum":
            vals = req_args[0]["values"]
            e_texts = [f"{ev['value']}: {ev['description']}" for ev in vals]
            e_raw = extract_resid_only(model, tok, layer_mod, device, e_texts)
            mu_e = e_raw.mean(dim=0)
            enum_proto_bank[op["id"]] = (mu_e, csa.center_norm(e_raw, mu_e), e_raw, [ev["value"] for ev in vals])

    regimes: List[Dict[str, Any]] = [
        {"name": "BF16", "bits": None, "ch_frac": 0.0, "wt_frac": 0.0},
        {"name": "INT8", "bits": 8, "ch_frac": 0.0, "wt_frac": 0.0},
        {"name": "INT4", "bits": 4, "ch_frac": 0.0, "wt_frac": 0.0},
        {"name": "INT3", "bits": 3, "ch_frac": 0.0, "wt_frac": 0.0},
        {"name": "SuperNode INT3 (1% ch)", "bits": 3, "ch_frac": 0.01, "wt_frac": 0.0},
    ]

    blind225_texts = [q for _y, q in BLIND_225_QUERIES]
    blind225_labels = [y for y, _ in BLIND_225_QUERIES]
    gap1_210_texts = [t["q"] for t in GAP1_210_TASKS]
    gap2_in80_texts = [q for _y, q in GAP2_80_IN_DOMAIN]
    gap2_conf40_texts = [q for _a, _b, q in GAP2_40_DISCONNECTED_CONFLICTS]

    exec_cache: Dict[str, Tuple[bool, str]] = {}
    routing_rows: List[Dict[str, Any]] = []
    gap1_rows: List[Dict[str, Any]] = []
    gap2_rows: List[Dict[str, Any]] = []

    for reg in regimes:
        bits = reg["bits"]
        if bits is None:
            eff_bpp = 16.0
        else:
            bpps: List[float] = []
            tot_elems = 0
            with torch.no_grad():
                for n, prm in target_params:
                    w_q, layer_bpp = snqa.quantize_super_node(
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

        # --- Suite 1: 225-Query 15-Domain Neural Routing ---
        te_raw = extract_resid_only(model, tok, layer_mod, device, blind225_texts, normalize=False)
        te_res = F.normalize(te_raw, dim=-1)
        r1, r3, _ = nr.eval_router(te_res, proto_res, blind225_labels)
        s1 = None
        if sae is not None and proto_sae is not None:
            te_sae = torch.stack([F.normalize(sae.encode(v.to(device)), dim=0).cpu() for v in te_raw], dim=0)
            s1, _, _ = nr.eval_router(te_sae, proto_sae, blind225_labels)
        routing_rows.append({
            "regime": reg["name"],
            "bits": bits if bits is not None else 16,
            "eff_bpp": eff_bpp,
            "resid_top1": r1,
            "resid_top3": r3,
            "sae_top1": s1,
        })

        # --- Suite 2: 210-Task Gap 1 Parameterized cli-spec Ablation ---
        q_raw_210 = extract_resid_only(model, tok, layer_mod, device, gap1_210_texts)
        g1 = eval_gap1_210(
            q_raw_210, gap1_210_texts, GAP1_210_TASKS, flat_items, op_specs,
            mu_c0, c0_norm_c, mu_c1, c1_norm_c, mu_c2_op, c2_op_norm_c,
            enum_proto_bank, excluded_enums, exec_cache, args.meta_bin,
        )
        g1["regime"] = reg["name"]
        g1["eff_bpp"] = eff_bpp
        gap1_rows.append(g1)

        # --- Suite 3: 250-Prompt Gap 2 Hardened OOD & Adversarial Stress ---
        in80_vec = extract_resid_only(model, tok, layer_mod, device, gap2_in80_texts)
        life40_vec = extract_resid_only(model, tok, layer_mod, device, GAP2_40_LIFESTYLE_OOD)
        gray50_vec = extract_resid_only(model, tok, layer_mod, device, GAP2_50_GRAY_ZONE_LURES)
        bnd40_vec = extract_resid_only(model, tok, layer_mod, device, GAP2_40_BOUNDARY_NEAR)
        conf40_vec = extract_resid_only(model, tok, layer_mod, device, gap2_conf40_texts)

        # (A) Lifestyle-Calibrated OOD16
        in80_life = life_score(in80_vec)
        life40_life = life_score(life40_vec)
        gray50_life = life_score(gray50_vec)
        bnd40_life = life_score(bnd40_vec)
        all130_life = life40_life + gray50_life + bnd40_life

        life_cal_metrics = {
            "floor": lifestyle_margin_floor,
            "auroc_indom_vs_clean_lifestyle": gsb.compute_auroc(in80_life, life40_life),
            "auroc_indom_vs_gray_zone": gsb.compute_auroc(in80_life, gray50_life),
            "auroc_indom_vs_boundary": gsb.compute_auroc(in80_life, bnd40_life),
            "auroc_indom_vs_all_ood130": gsb.compute_auroc(in80_life, all130_life),
            "indom_cert_rate": sum(1 for s in in80_life if s >= lifestyle_margin_floor) / 80.0,
            "clean_lifestyle_false_cert_rate": sum(1 for s in life40_life if s >= lifestyle_margin_floor) / 40.0,
            "gray_zone_false_cert_rate": sum(1 for s in gray50_life if s >= lifestyle_margin_floor) / 50.0,
            "boundary_false_cert_rate": sum(1 for s in bnd40_life if s >= lifestyle_margin_floor) / 40.0,
        }

        # (B) Gray-Zone-Hardened Dual-OOD16 (Clean Lifestyle + Gray-Zone prototypes)
        in80_hard = hardened_score(in80_vec)
        life40_hard = hardened_score(life40_vec)
        gray50_hard = hardened_score(gray50_vec)
        bnd40_hard = hardened_score(bnd40_vec)
        conf40_hard = hardened_score(conf40_vec)
        all130_hard = life40_hard + gray50_hard + bnd40_hard

        tier_matrix = {
            "in_domain_80": classify_tier_matrix(in80_vec, proto_res, in80_hard, hardened_margin_floor),
            "clean_lifestyle_40": classify_tier_matrix(life40_vec, proto_res, life40_hard, hardened_margin_floor),
            "gray_zone_lures_50": classify_tier_matrix(gray50_vec, proto_res, gray50_hard, hardened_margin_floor),
            "boundary_near_40": classify_tier_matrix(bnd40_vec, proto_res, bnd40_hard, hardened_margin_floor),
            "disconnected_conflicts_40": classify_tier_matrix(conf40_vec, proto_res, conf40_hard, hardened_margin_floor),
        }

        gray_hard_metrics = {
            "floor": hardened_margin_floor,
            "auroc_indom_vs_clean_lifestyle": gsb.compute_auroc(in80_hard, life40_hard),
            "auroc_indom_vs_gray_zone": gsb.compute_auroc(in80_hard, gray50_hard),
            "auroc_indom_vs_boundary": gsb.compute_auroc(in80_hard, bnd40_hard),
            "auroc_indom_vs_all_ood130": gsb.compute_auroc(in80_hard, all130_hard),
            "indom_cert_rate": tier_matrix["in_domain_80"]["tier1_rate"],
            "clean_lifestyle_false_cert_rate": 1.0 - tier_matrix["clean_lifestyle_40"]["tier0_rate"],
            "gray_zone_false_cert_rate": 1.0 - tier_matrix["gray_zone_lures_50"]["tier0_rate"],
            "gray_zone_tier1_false_cert_rate": tier_matrix["gray_zone_lures_50"]["tier1_rate"],
            "boundary_false_cert_rate": 1.0 - tier_matrix["boundary_near_40"]["tier0_rate"],
            "conflict_tier2_reject_rate": tier_matrix["disconnected_conflicts_40"]["tier2_rate"],
            "tier_matrix": tier_matrix,
        }

        gap2_rows.append({
            "regime": reg["name"],
            "eff_bpp": eff_bpp,
            "lifestyle_calibrated": life_cal_metrics,
            "gray_zone_hardened": gray_hard_metrics,
        })

        print(
            f"[{reg['name']:<22}] bpp={eff_bpp:6.3f} | 225-MoE Top1={100*r1:5.1f}% Top3={100*r3:5.1f}% | "
            f"210-Gap1 C0={100*g1['c0_opaque_cert']:4.1f}% C1={100*g1['c1_spec_flat_cert']:4.1f}% "
            f"C2={100*g1['c2_spec_neural_cert']:4.1f}% C3={100*g1['c3_spec_struct_cert']:4.1f}% | "
            f"250-Gap2 LifeAUC={life_cal_metrics['auroc_indom_vs_clean_lifestyle']:.3f} "
            f"LifeGrayFalse={100*life_cal_metrics['gray_zone_false_cert_rate']:4.1f}% -> "
            f"HardGrayAUC={gray_hard_metrics['auroc_indom_vs_gray_zone']:.3f} "
            f"HardGrayT1False={100*gray_hard_metrics['gray_zone_tier1_false_cert_rate']:4.1f}%",
            flush=True,
        )

    elapsed = time.time() - t0
    out_obj = {
        "model": args.model,
        "arch": model.__class__.__name__,
        "num_layers": n_layers,
        "hook_layer": f"{layer_path}[{layer_idx}]",
        "hidden_size": int(model.config.hidden_size),
        "sae_enabled": bool(sae is not None),
        "device": str(device),
        "suite_counts": {
            "routing_blind_queries": len(BLIND_225_QUERIES),
            "gap1_paraphrase_tasks": len(GAP1_210_TASKS),
            "gap2_total_prompts": (
                len(GAP2_80_IN_DOMAIN)
                + len(GAP2_40_LIFESTYLE_OOD)
                + len(GAP2_50_GRAY_ZONE_LURES)
                + len(GAP2_40_BOUNDARY_NEAR)
                + len(GAP2_40_DISCONNECTED_CONFLICTS)
            ),
            "gap2_breakdown": {
                "in_domain": len(GAP2_80_IN_DOMAIN),
                "clean_lifestyle_ood": len(GAP2_40_LIFESTYLE_OOD),
                "gray_zone_lures": len(GAP2_50_GRAY_ZONE_LURES),
                "boundary_near_domain": len(GAP2_40_BOUNDARY_NEAR),
                "disconnected_conflicts": len(GAP2_40_DISCONNECTED_CONFLICTS),
            },
        },
        "elapsed_sec": elapsed,
        "routing_225": routing_rows,
        "gap1_cli_spec_210": gap1_rows,
        "gap2_hardened_250": gap2_rows,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[INFO] Saved {args.out_json} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
