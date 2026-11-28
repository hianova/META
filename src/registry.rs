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
