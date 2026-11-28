//! Registry & live subprocess executor for the 15 domain expert engines.

use crate::ffi::B4State;
use std::env;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct ExpertSpec {
    pub id: usize,
    pub name: &'static str,
    pub domain: &'static str,
    pub rel_bin: &'static str,
    pub probe_args: &'static [&'static str],
    pub keywords: &'static [&'static str],
}

pub const EXPERTS: [ExpertSpec; 15] = [
    ExpertSpec {
        id: 0,
        name: "MATH",
        domain: "Mathematics, Lattices, Homology & Cryptography",
        rel_bin: "MATH/build/math",
        probe_args: &["selftest"],
        keywords: &[
            "math", "lattice", "e8", "homology", "betti", "manifold", "k3", "prime", "group",
            "cohomology", "theorem", "cryptography", "algebra", "topology", "s2", "t2",
            "optimization", "graph", "spectral", "convex",
        ],
    },
    ExpertSpec {
        id: 1,
        name: "PHY",
        domain: "Discrete Physics, Gauge Theory & Spacetime",
        rel_bin: "PHY/gauge/build/null_cone_windtunnel",
        probe_args: &[],
        keywords: &[
            "physics", "phy", "gauge", "spacetime", "lorentz", "lagrangian", "yang", "mills",
            "su2", "u1", "momentum", "relativistic", "null", "cone", "hamiltonian", "scar",
        ],
    },
    ExpertSpec {
        id: 2,
        name: "CHEM",
        domain: "Ab Initio Quantum Chemistry & Molecular Brackets",
        rel_bin: "CHEM/build/chem_cli",
        probe_args: &["selftest"],
        keywords: &[
            "chem", "chemistry", "molecule", "molecular", "orbital", "fci", "hartree", "fock",
            "electron", "bond", "reaction", "atom", "hamiltonian", "stoichiometry", "catalyst",
            "protein", "compbio", "peptide", "ligand", "folding", "biomolecular", "structure",
        ],
    },
    ExpertSpec {
        id: 3,
        name: "QUA",
        domain: "Fault-Tolerant Quantum Circuits, QEC & PQC",
        rel_bin: "QUA/qcc/build/qcc",
        probe_args: &["selftest"],
        keywords: &[
            "quantum", "qubit", "qec", "qcc", "ftqc", "clifford", "t-gate", "magic", "surface",
            "decoder", "stabilizer", "shor", "kyber", "dilithium", "circuit", "qldpc",
            "post-quantum", "entanglement", "annealing", "algorithm",
        ],
    },
    ExpertSpec {
        id: 4,
        name: "ELE",
        domain: "Electromagnetics, Power, RF & Silicon RTL",
        rel_bin: "ELE/build/ele_cli",
        probe_args: &["selftest"],
        keywords: &[
            "ele", "circuit", "em", "electromagnetic", "passivity", "sparameter", "kyp",
            "silicon", "rtl", "verilator", "sbox", "masking", "power", "impedance", "antenna",
            "hardware", "inference", "chip", "asic", "fpga", "accelerator", "cuda", "tensor",
        ],
    },
    ExpertSpec {
        id: 5,
        name: "ROBO",
        domain: "Embodied Robotics, 6-DoF Kinematics & Safety Shield",
        rel_bin: "ROBO/build/robo_cli",
        probe_args: &["selftest"],
        keywords: &[
            "robot", "robo", "kinematics", "6-dof", "torque", "manipulator", "vla", "contact",
            "locomotion", "actuator", "collision", "trajectory", "gripper", "mujoco", "safety",
            "autonomous", "reinforcement", "control", "navigation", "action",
        ],
    },
    ExpertSpec {
        id: 6,
        name: "ECON",
        domain: "Game Theory, Mechanism Design & Safety Margins",
        rel_bin: "ECON/build/econ_cli",
        probe_args: &["selftest"],
        keywords: &[
            "econ", "economy", "arbitrage", "auction", "equilibrium", "nash", "mechanism",
            "payoff", "welfare", "pricing", "incentive", "martingale", "drc", "regulatory",
            "clearinghouse", "margin",
        ],
    },
    ExpertSpec {
        id: 7,
        name: "MKT",
        domain: "Market Microstructure, Volatility & Portfolio Risk",
        rel_bin: "MKT/build/mkt_cli",
        probe_args: &["selftest"],
        keywords: &[
            "mkt", "market", "orderbook", "volatility", "svi", "variance", "portfolio", "var",
            "hedging", "drawdown", "tick", "liquidity", "spread", "options", "risk",
        ],
    },
    ExpertSpec {
        id: 8,
        name: "INFO",
        domain: "Algorithmic Information, MDL & Universal Compression",
        rel_bin: "INFO/build/info",
        probe_args: &["selftest"],
        keywords: &[
            "info", "kolmogorov", "solomonoff", "hutter", "mdl", "bpb", "shannon", "compress",
            "entropy", "ctw", "ppm", "universal", "prior", "bitstream", "codec",
            "coding", "diagnostic", "diagnostics", "observability", "telemetry", "neural",
        ],
    },
    ExpertSpec {
        id: 9,
        name: "NODE",
        domain: "Deterministic Distributed Systems, DBSP & Consensus",
        rel_bin: "NODE/build/node",
        probe_args: &["selftest"],
        keywords: &[
            "node", "distributed", "wal", "dbsp", "consensus", "udp", "snapshot", "raft",
            "replication", "deterministic", "simulation", "vm", "compactor", "storage",
            "agent", "agents", "agentic", "orchestration", "harness", "runtime", "datacenter",
        ],
    },
    ExpertSpec {
        id: 10,
        name: "SOUND",
        domain: "Belnap B4 Logic, Cech Sheaf H^1 & Epistemics",
        rel_bin: "SOUND/build/sound",
        probe_args: &["selftest"],
        keywords: &[
            "sound", "belnap", "b4", "sheaf", "cech", "holonomy", "epistemic", "paraconsistent",
            "presupposition", "contradiction", "vendler", "cohomology", "modal", "logic",
            "policy", "norm", "guardrail", "alignment", "behavior", "reasoning", "verification",
        ],
    },
    ExpertSpec {
        id: 11,
        name: "NATURE",
        domain: "Cross-Domain Unification & Physical Conservation",
        rel_bin: "NATURE/build/nature",
        probe_args: &["selftest"],
        keywords: &[
            "nature", "trinity", "conservation", "cancellation", "freeze", "unification",
            "symmetry", "noether", "universal", "bridge", "invariant", "renormalization",
        ],
    },
    ExpertSpec {
        id: 12,
        name: "BLOOM",
        domain: "Metal-First GPU Rendering, Signed Distance & UI",
        rel_bin: "BLOOM/build/test_bloom_sdk",
        probe_args: &[],
        keywords: &[
            "bloom", "metal", "gpu", "shader", "render", "sdf", "raster", "vrs", "ui", "frame",
            "triangle", "embodied", "canvas", "scene", "graphics",
            "visual", "vision", "meshlet", "raymarching", "diffusion",
        ],
    },
    ExpertSpec {
        id: 13,
        name: "LEX",
        domain: "Offline Zero-Hardcode NLP & Daqian Keyboard Engine",
        rel_bin: "LEX/target/release/lex",
        probe_args: &["selftest"],
        keywords: &[
            "lex", "bopomofo", "daqian", "keyboard", "viterbi", "homophone", "token", "zhuyin",
            "disambig", "phonology", "typingslip", "su3cl3", "nlp", "morpheme", "qwerty",
            "llm", "llms", "language", "natural", "prompt", "semantic", "generative",
            "tool-using", "claude",
        ],
    },
    ExpertSpec {
        id: 14,
        name: "TIME",
        domain: "Strict-Causal Phase Drift, Scars & Forecasting",
        rel_bin: "Time/target/release/time-oracle",
        probe_args: &["--help"],
        keywords: &[
            "time", "causal", "jsd", "phase", "drift", "scar", "epoch", "chronometer", "regime",
            "forecast", "horizon", "crystallize", "fracton", "temporal", "diachronic",
            "emergence", "chronological", "citation", "trend",
        ],
    },
];

#[derive(Clone, Debug)]
pub struct ExecVerdict {
    pub expert_id: usize,
    pub name: &'static str,
    pub binary_found: bool,
    pub b4: B4State,
    pub elapsed_ms: f64,
    pub numeric_tag: u32,
    pub summary_line: String,
    pub stdout_full: String,
}

pub fn experts_root() -> PathBuf {
    if let Ok(p) = env::var("META_EXPERTS_ROOT") {
        return PathBuf::from(p);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".."))
}

pub fn fnv1a_nonzero_tag(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    if h == 0 { 1 } else { h }
}

pub fn probe_expert_live(expert_id: usize, query: &str) -> ExecVerdict {
    let spec = &EXPERTS[expert_id];
    let args = dynamic_args(spec, query);
    run_expert_with_args(expert_id, &args)
}

fn run_expert_with_args(expert_id: usize, args: &[String]) -> ExecVerdict {
    let spec = &EXPERTS[expert_id];
    let bin_path = experts_root().join(spec.rel_bin);
    if !bin_path.is_file() {
        return ExecVerdict {
            expert_id,
            name: spec.name,
            binary_found: false,
            b4: B4State::Bot,
            elapsed_ms: 0.0,
            numeric_tag: fnv1a_nonzero_tag(spec.name.as_bytes()),
            summary_line: format!("binary not found ({})", bin_path.display()),
            stdout_full: String::new(),
        };
    }

    let t0 = Instant::now();
    let out = Command::new(&bin_path).args(args).output();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    match out {
        Ok(res) => {
            let stdout = String::from_utf8_lossy(&res.stdout);
            let stderr = String::from_utf8_lossy(&res.stderr);
            let combined = if !stdout.trim().is_empty() {
                stdout.as_ref()
            } else {
                stderr.as_ref()
            };
            let stdout_full: String = combined.chars().take(1536).collect();
            let first_line = combined
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("OK")
                .chars()
                .take(100)
                .collect::<String>();
            let b4 = if res.status.success() {
                B4State::True
            } else {
                B4State::False
            };
            let tag = fnv1a_nonzero_tag(format!("{}:{}", spec.name, first_line).as_bytes());
            ExecVerdict {
                expert_id,
                name: spec.name,
                binary_found: true,
                b4,
                elapsed_ms,
                numeric_tag: tag,
                summary_line: first_line,
                stdout_full,
            }
        }
        Err(e) => ExecVerdict {
            expert_id,
            name: spec.name,
            binary_found: false,
            b4: B4State::Bot,
            elapsed_ms,
            numeric_tag: fnv1a_nonzero_tag(spec.name.as_bytes()),
            summary_line: format!("spawn error: {e}"),
            stdout_full: String::new(),
        },
    }
}

/// Typed CLI Spec schema definitions mirroring explicit semantic interfaces (zero-dep SSOT).
#[derive(Clone, Copy, Debug)]
pub struct ArgEnumSpec {
    pub value: &'static str,
    pub aliases: &'static [&'static str],
    pub description: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub struct ArgSpec {
    pub name: &'static str,
    pub kind: &'static str,
    pub required: bool,
    pub description: &'static str,
    pub pattern: Option<&'static str>,
    pub values: &'static [ArgEnumSpec],
}

#[derive(Clone, Copy, Debug)]
pub struct CliOpSpec {
    pub id: &'static str,
    pub expert: &'static str,
    pub op: &'static str,
    pub summary: &'static str,
    pub domain_semantics: &'static str,
    pub args: &'static [ArgSpec],
}

const LATTICE_PRESETS: [ArgEnumSpec; 8] = [
    ArgEnumSpec {
        value: "e8",
        aliases: &["e8", "e_8"],
        description: "Positive-definite even unimodular E8 root lattice of rank 8 and signature +8",
    },
    ArgEnumSpec {
        value: "neg_e8",
        aliases: &["neg_e8", "-e8", "negative definite", "negative-definite"],
        description: "Negative-definite even unimodular lattice inverse to E8 with signature -8",
    },
    ArgEnumSpec {
        value: "h",
        aliases: &["hyperbolic plane", "hyperbolic", "lattice h"],
        description: "Rank-2 indefinite even unimodular hyperbolic plane lattice H with signature 0",
    },
    ArgEnumSpec {
        value: "cp2",
        aliases: &["cp2", "cp^2", "complex projective plane"],
        description: "Rank-1 odd positive-definite intersection form on complex projective plane CP2",
    },
    ArgEnumSpec {
        value: "s2xs2",
        aliases: &["s2xs2", "s2 x s2", "s^2 x s^2"],
        description: "Even unimodular intersection form on Cartesian product of two 2-spheres S2 x S2",
    },
    ArgEnumSpec {
        value: "enriques",
        aliases: &["enriques"],
        description: "Rank-10 indefinite lattice invariant for an Enriques algebraic surface",
    },
    ArgEnumSpec {
        value: "k3",
        aliases: &["k3"],
        description: "Even unimodular K3 surface intersection lattice of rank 22 and signature -16",
    },
    ArgEnumSpec {
        value: "2e8",
        aliases: &["2e8", "e8+e8", "e8 + e8", "direct sum"],
        description: "Direct sum of two E8 root lattices forming a rank-16 positive-definite form",
    },
];

const HOMOLOGY_PRESETS: [ArgEnumSpec; 6] = [
    ArgEnumSpec {
        value: "s2",
        aliases: &["s2", "s^2", "2-sphere", "two-sphere"],
        description: "Compact orientable 2-sphere surface manifold S2 with Euler characteristic 2",
    },
    ArgEnumSpec {
        value: "t2",
        aliases: &["t2", "t^2", "2-torus", "torus"],
        description: "Flat orientable 2-torus manifold T2 with genus 1 and Euler characteristic 0",
    },
    ArgEnumSpec {
        value: "rp2",
        aliases: &["rp2", "rp^2", "real projective plane"],
        description: "Non-orientable real projective plane RP2 carrying Z/2Z first homology torsion",
    },
    ArgEnumSpec {
        value: "klein",
        aliases: &["klein", "klein bottle"],
        description: "Compact non-orientable Klein bottle manifold with Z + Z/2Z torsion homology",
    },
    ArgEnumSpec {
        value: "s3",
        aliases: &["s3", "s^3", "3-sphere", "3-dimensional sphere"],
        description: "Simply connected 3-dimensional hypersphere S3 with vanishing middle Betti numbers",
    },
    ArgEnumSpec {
        value: "s4",
        aliases: &["s4", "s^4", "4-sphere", "4-dimensional sphere"],
        description: "Compact 4-dimensional hypersphere S4 with Betti numbers b0=1 and b4=1",
    },
];

const BOOL_FLAG_ENUM: [ArgEnumSpec; 2] = [
    ArgEnumSpec {
        value: "0",
        aliases: &["0", "false", "non-trivial"],
        description: "Fundamental group pi_1 is non-trivial",
    },
    ArgEnumSpec {
        value: "1",
        aliases: &["1", "true", "simply connected", "trivial"],
        description: "Manifold is simply connected with trivial fundamental group pi_1 = 1",
    },
];

const LATTICE_ARGS: [ArgSpec; 1] = [ArgSpec {
    name: "preset",
    kind: "enum",
    required: true,
    description: "Canonical bilinear intersection lattice preset identifier",
    pattern: None,
    values: &LATTICE_PRESETS,
}];

const HOMOLOGY_ARGS: [ArgSpec; 1] = [ArgSpec {
    name: "preset",
    kind: "enum",
    required: true,
    description: "Compact topological space preset for cellular Betti and torsion computation",
    pattern: None,
    values: &HOMOLOGY_PRESETS,
}];

const DIM_ARGS: [ArgSpec; 2] = [
    ArgSpec {
        name: "dim",
        kind: "integer",
        required: true,
        description: "Topological manifold dimension as an unsigned integer",
        pattern: Some("^[0-9]+$"),
        values: &[],
    },
    ArgSpec {
        name: "pi1_trivial",
        kind: "enum",
        required: false,
        description: "Flag indicating whether the fundamental group is trivial",
        pattern: None,
        values: &BOOL_FLAG_ENUM,
    },
];

const LEX_DECODE_ARGS: [ArgSpec; 1] = [ArgSpec {
    name: "raw",
    kind: "literal_token",
    required: true,
    description: "Raw QWERTY Daqian bopomofo keystroke string containing ASCII letters, digits, or phonetic punctuation",
    pattern: Some("^[a-z0-9,./;-]{4,}$"),
    values: &[],
}];

const INFO_PATH_ARGS: [ArgSpec; 1] = [ArgSpec {
    name: "path",
    kind: "path",
    required: false,
    description: "Filesystem path to target byte stream for bits-per-byte compression evaluation",
    pattern: None,
    values: &[],
}];

pub const CLI_SPEC: &[CliOpSpec] = &[
    CliOpSpec {
        id: "math.classify_lattice",
        expert: "MATH",
        op: "classify-lattice",
        summary: "Classify symmetric unimodular bilinear lattice forms by rank, parity, and signature invariants.",
        domain_semantics: "Pure algebraic topology and quadratic form classification across definite and indefinite manifold intersection pairings.",
        args: &LATTICE_ARGS,
    },
    CliOpSpec {
        id: "math.classify_homology",
        expert: "MATH",
        op: "classify-homology",
        summary: "Compute cellular homology groups, Betti numbers, torsion coefficients, and Euler characteristic of a manifold.",
        domain_semantics: "Discrete algebraic topology and CW-complex chain boundary reduction for low-dimensional manifolds.",
        args: &HOMOLOGY_ARGS,
    },
    CliOpSpec {
        id: "math.classify_dim",
        expert: "MATH",
        op: "classify-dim",
        summary: "Inspect surgery L-group obstruction and topological classification invariants for a given manifold dimension.",
        domain_semantics: "Differential and topological manifold surgery theory parameterized by dimension and fundamental group.",
        args: &DIM_ARGS,
    },
    CliOpSpec {
        id: "nature.check_cohomology",
        expert: "NATURE",
        op: "check-cohomology",
        summary: "Verify non-trivial Mobius strip sheaf cohomology holonomy obstruction in group Z4.",
        domain_semantics: "Discrete sheaf cohomology and local-to-global gluing obstruction verification.",
        args: &[],
    },
    CliOpSpec {
        id: "nature.check_cancellation",
        expert: "NATURE",
        op: "check-cancellation",
        summary: "Audit cross-pillar washout cancellation law consistency invariant and return certified verdict.",
        domain_semantics: "Cross-domain conservation cancellation and symmetry consistency law verifier.",
        args: &[],
    },
    CliOpSpec {
        id: "nature.check_freeze",
        expert: "NATURE",
        op: "check-freeze",
        summary: "Verify invariant topological freezing and scale-separation bounds under cross-domain perturbation.",
        domain_semantics: "Renormalization invariance and conservation stability check across physical and epistemic scales.",
        args: &[],
    },
    CliOpSpec {
        id: "nature.check_epistemic",
        expert: "NATURE",
        op: "check-epistemic",
        summary: "Evaluate cross-pillar epistemic consistency limits and logical admissibility constraints.",
        domain_semantics: "Epistemic coherence boundary verifier connecting mathematical invariants and empirical state logic.",
        args: &[],
    },
    CliOpSpec {
        id: "node.vm_demo",
        expert: "NODE",
        op: "vm-demo",
        summary: "Execute deterministic replicated bytecode virtual machine trace with step fuel metering and state snapshot hash.",
        domain_semantics: "Deterministic fault-tolerant state-machine VM execution with gas/fuel accounting and snapshot digest.",
        args: &[],
    },
    CliOpSpec {
        id: "node.dbsp_demo",
        expert: "NODE",
        op: "dbsp-demo",
        summary: "Verify exact incremental differential dataflow DBSP relational stream state synchronization against full recompute.",
        domain_semantics: "Streaming Z-set incremental circuit maintenance and relational view synchronization in DBSP.",
        args: &[],
    },
    CliOpSpec {
        id: "node.wal_audit",
        expert: "NODE",
        op: "wal-audit",
        summary: "Audit write-ahead transaction log segment integrity and deterministic crash-recovery replay invariants.",
        domain_semantics: "Replicated storage engine durability and deterministic write-ahead log sequence verification.",
        args: &[],
    },
    CliOpSpec {
        id: "lex.decode",
        expert: "LEX",
        op: "decode",
        summary: "Decode zero-switch Taiwanese Daqian keyboard bopomofo phonetic keystrokes into Traditional Chinese characters.",
        domain_semantics: "Noisy-channel Viterbi phonological decoding over Zhuyin QWERTY keyboard layouts without English mode switching.",
        args: &LEX_DECODE_ARGS,
    },
    CliOpSpec {
        id: "lex.disambig",
        expert: "LEX",
        op: "disambig",
        summary: "Run homophone disambiguation benchmark using contextual discourse fibers over Chinese word lattices.",
        domain_semantics: "Context-sensitive Chinese homophone resolution over phonetic character ambiguities.",
        args: &[],
    },
    CliOpSpec {
        id: "lex.evolve",
        expert: "LEX",
        op: "evolve",
        summary: "Execute online lexicon adaptation and adaptive key-transition heatmap telemetry verification.",
        domain_semantics: "Incremental user keyboard adaptation and dynamic phonological prior calibration.",
        args: &[],
    },
    CliOpSpec {
        id: "info.eval_bpb",
        expert: "INFO",
        op: "eval-bpb",
        summary: "Measure universal bits-per-byte lossless compression rate over a file using context-tree weighting.",
        domain_semantics: "Algorithmic information theory Minimum Description Length compression measurement.",
        args: &INFO_PATH_ARGS,
    },
];

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Emit the machine-readable Typed CLI Spec (`meta.cli.spec.v1`) as canonical JSON.
pub fn cli_spec_json() -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(8192);
    out.push_str("{\n  \"schema_version\": \"meta.cli.spec.v1\",\n  \"operations\": [\n");
    for (oi, spec) in CLI_SPEC.iter().enumerate() {
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "      \"id\": {},", json_escape(spec.id));
        let _ = writeln!(out, "      \"expert\": {},", json_escape(spec.expert));
        let _ = writeln!(out, "      \"op\": {},", json_escape(spec.op));
        let _ = writeln!(out, "      \"summary\": {},", json_escape(spec.summary));
        let _ = writeln!(
            out,
            "      \"domain_semantics\": {},",
            json_escape(spec.domain_semantics)
        );
        out.push_str("      \"args\": [");
        if spec.args.is_empty() {
            out.push_str("]\n");
        } else {
            out.push('\n');
            for (ai, arg) in spec.args.iter().enumerate() {
                out.push_str("        {\n");
                let _ = writeln!(out, "          \"name\": {},", json_escape(arg.name));
                let _ = writeln!(out, "          \"kind\": {},", json_escape(arg.kind));
                let _ = writeln!(out, "          \"required\": {},", arg.required);
                let _ = writeln!(
                    out,
                    "          \"description\": {},",
                    json_escape(arg.description)
                );
                match arg.pattern {
                    Some(pat) => {
                        let _ = writeln!(out, "          \"pattern\": {},", json_escape(pat));
                    }
                    None => out.push_str("          \"pattern\": null,\n"),
                }
                out.push_str("          \"values\": [");
                if arg.values.is_empty() {
                    out.push_str("]\n");
                } else {
                    out.push('\n');
                    for (vi, val) in arg.values.iter().enumerate() {
                        let comma = if vi + 1 < arg.values.len() { "," } else { "" };
                        let aliases_json: Vec<String> =
                            val.aliases.iter().map(|a| json_escape(a)).collect();
                        let _ = writeln!(
                            out,
                            "            {{\"value\": {}, \"aliases\": [{}], \"description\": {}}}{}",
                            json_escape(val.value),
                            aliases_json.join(", "),
                            json_escape(val.description),
                            comma
                        );
                    }
                    out.push_str("          ]\n");
                }
                let comma = if ai + 1 < spec.args.len() { "," } else { "" };
                let _ = writeln!(out, "        }}{comma}");
            }
            out.push_str("      ]\n");
        }
        let comma = if oi + 1 < CLI_SPEC.len() { "," } else { "" };
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}");
    out
}

fn validate_one_arg(arg: &ArgSpec, raw: Option<&str>) -> Result<(), String> {
    let Some(v) = raw.filter(|s| !s.is_empty()) else {
        if arg.required {
            return Err(format!("missing required typed arg '{}'", arg.name));
        }
        return Ok(());
    };
    match arg.kind {
        "enum" => {
            if !arg.values.iter().any(|ev| ev.value == v) {
                return Err(format!("invalid enum value '{v}' for arg '{}'", arg.name));
            }
        }
        "integer" => {
            if v.parse::<u32>().is_err() {
                return Err(format!("invalid integer '{v}' for arg '{}'", arg.name));
            }
        }
        "literal_token" => {
            if !v.bytes().all(|b| b.is_ascii() && !b.is_ascii_control()) {
                return Err(format!("invalid literal_token '{v}' for arg '{}'", arg.name));
            }
        }
        "path" => {
            if v.trim().is_empty() {
                return Err(format!("empty path for arg '{}'", arg.name));
            }
        }
        other => {
            return Err(format!("unsupported arg kind '{other}'"));
        }
    }
    Ok(())
}

/// Validate parameterized IR arguments deterministically against `CLI_SPEC`.
pub fn validate_typed_ir(
    expert_name: &str,
    op: &str,
    arg1: Option<&str>,
    arg2: Option<&str>,
) -> Result<(), String> {
    let Some(spec) = CLI_SPEC
        .iter()
        .find(|s| s.expert.eq_ignore_ascii_case(expert_name) && s.op == op)
    else {
        return Ok(());
    };
    if spec.args.is_empty() && (arg1.is_some() || arg2.is_some()) {
        return Err(format!("unexpected argument for {} {}", spec.expert, spec.op));
    }
    if spec.args.len() == 1 && arg2.is_some() {
        return Err(format!("too many arguments for {} {}", spec.expert, spec.op));
    }
    if let Some(a0) = spec.args.first() {
        validate_one_arg(a0, arg1)?;
    }
    if let Some(a1) = spec.args.get(1) {
        validate_one_arg(a1, arg2)?;
    }
    Ok(())
}

/// Execute parameterized typed IR command strictly grounded in sibling expert CLIs.
pub fn exec_typed_ir(
    expert_name: &str,
    op: &str,
    arg1: Option<&str>,
    arg2: Option<&str>,
) -> Result<ExecVerdict, String> {
    let eid = EXPERTS
        .iter()
        .position(|e| e.name.eq_ignore_ascii_case(expert_name))
        .ok_or_else(|| format!("unknown expert: {expert_name}"))?;

    validate_typed_ir(expert_name, op, arg1, arg2)?;

    let args: Vec<String> = match EXPERTS[eid].name {
        "MATH" => match op {
            "classify-lattice" => vec![
                "classify-lattice".to_string(),
                "--preset".to_string(),
                arg1.ok_or("missing preset")?.to_string(),
            ],
            "classify-homology" => vec![
                "classify-homology".to_string(),
                "--preset".to_string(),
                arg1.ok_or("missing preset")?.to_string(),
            ],
            "classify-dim" => vec![
                "classify-dim".to_string(),
                "--dim".to_string(),
                arg1.ok_or("missing dim")?.to_string(),
                "--pi1-trivial".to_string(),
                arg2.unwrap_or("1").to_string(),
            ],
            "selftest" => vec!["selftest".to_string()],
            _ => return Err(format!("unsupported MATH op: {op}")),
        },
        "NATURE" => match op {
            "check-cohomology" | "check-cancellation" | "check-freeze" | "check-epistemic"
            | "selftest" => vec![op.to_string()],
            _ => return Err(format!("unsupported NATURE op: {op}")),
        },
        "NODE" => match op {
            "vm-demo" | "dbsp-demo" | "wal-audit" | "selftest" => vec![op.to_string()],
            _ => return Err(format!("unsupported NODE op: {op}")),
        },
        "LEX" => match op {
            "decode" => vec!["decode".to_string(), arg1.ok_or("missing raw")?.to_string()],
            "disambig" | "evolve" | "selftest" => vec![op.to_string()],
            _ => return Err(format!("unsupported LEX op: {op}")),
        },
        "INFO" => match op {
            "eval-bpb" => {
                let target = arg1
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("README.md"));
                vec!["eval-bpb".to_string(), target.to_string_lossy().into_owned()]
            }
            "selftest" => vec!["selftest".to_string()],
            _ => return Err(format!("unsupported INFO op: {op}")),
        },
        _ => {
            if op == "selftest" {
                vec!["selftest".to_string()]
            } else {
                EXPERTS[eid].probe_args.iter().map(|s| (*s).to_string()).collect()
            }
        }
    };

    Ok(run_expert_with_args(eid, &args))
}

fn dynamic_args(spec: &ExpertSpec, query: &str) -> Vec<String> {
    let ql = query.to_ascii_lowercase();
    if spec.name == "MATH" {
        for preset in ["e8", "k3", "enriques", "2e8", "cp2"] {
            if ql.contains(preset) {
                return vec![
                    "classify-lattice".to_string(),
                    "--preset".to_string(),
                    preset.to_string(),
                ];
            }
        }
        for preset in ["t2", "s2", "rp2", "klein", "s3"] {
            if ql.split(|c: char| !c.is_alphanumeric()).any(|t| t == preset) {
                return vec![
                    "classify-homology".to_string(),
                    "--preset".to_string(),
                    preset.to_string(),
                ];
            }
        }
    }
    if spec.name == "LEX" && ql.contains("disambig") {
        return vec!["disambig".to_string()];
    }
    spec.probe_args.iter().map(|s| (*s).to_string()).collect()
}
