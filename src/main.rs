mod ffi;
mod lex_chain;
mod registry;
mod router;

use ffi::{B4State, MetaEngine, MetaHalfspaceRaw, MetaRouteDecisionRaw, MetaTier, META_MAX_EXPERTS};
use lex_chain::{run_verified_chain, run_verified_chain_tiered};
use registry::{cli_spec_json, exec_typed_ir, json_escape, probe_expert_live, ExecVerdict, EXPERTS};
use router::{parse_scores_json, score_query_q16};
use std::env;
use std::fs;
use std::io::{self, BufRead};
use std::process;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "META v1.1.0 — 15-Domain Typed Neuro-Symbolic MoE Router, FLOW Ring-0 Gate & LEX Firewall\n\n\
        USAGE:\n\
          meta selftest                               Run FLOW ABI + Pure-GPR Ring-0 + B4/Sheaf self-test\n\
          meta list                                   List all 15 expert domains and binary discovery status\n\
          meta route <query...> [--exec] [--json]     Score & route query through Ring-0 gate (optional live exec/JSON)\n\
          meta route-batch [--exec] --json            Read newline-delimited queries from stdin and emit JSON array\n\
          meta chain <query...>                       Run full Router -> Live Expert -> Sheaf H^1 -> LEX Firewall chain\n\
          meta cli-spec [--json]                      Emit machine-readable Standard Typed CLI Spec (meta.cli.spec.v1)\n\
          meta exec-ir <EXPERT> <OP> [ARG1] [ARG2]    Execute parameterized Typed IR command on sibling expert\n\
          meta trace-pack <out.flwa>                  Pack Ring-0 engine telemetry into compact FLWA binary wire\n\
          meta trace-unpack <in.flwa>                 Verify & decode FLWA binary wire telemetry snapshot\n\
          meta wormhole-bridge                        Run LEX x META + ROBO x META + MATH x NATURE bridge checks\n\
          meta bench-moe [--scores-json <path>]       Benchmark 15-domain routing + live certified dispatch + firewall\n\
          meta bench-gaps                             Benchmark 3-tier OOD separation, disconnected conflicts & Typed IR\n"
    );
}

fn route_single_query(
    eng: &mut MetaEngine,
    query: &str,
    do_exec: bool,
) -> (MetaRouteDecisionRaw, Option<ExecVerdict>) {
    let scores = score_query_q16(query);
    let dec = eng.route_decide(&scores, 4096, 49152);
    let gate = B4State::from_u32(dec.b4_gate);
    let exec = if do_exec && gate != B4State::Bot {
        Some(probe_expert_live(dec.top1_id as usize, query))
    } else {
        None
    };
    (dec, exec)
}

fn format_route_json(
    query: &str,
    dec: &MetaRouteDecisionRaw,
    exec: Option<&ExecVerdict>,
) -> String {
    let top1 = EXPERTS[dec.top1_id as usize].name;
    let top2 = EXPERTS[dec.top2_id as usize].name;
    let tier = MetaTier::from_u32(dec.tier).label();
    let gate = B4State::from_u32(dec.b4_gate).label();
    let dual = dec.dual_expert != 0;
    let exec_part = if let Some(ev) = exec {
        format!(
            ",\"exec\":{{\"expert\":{},\"expert_id\":{},\"binary_found\":{},\"b4\":{},\"elapsed_ms\":{:.3},\"numeric_tag\":{},\"summary\":{}}}",
            json_escape(ev.name),
            ev.expert_id,
            ev.binary_found,
            json_escape(ev.b4.label()),
            ev.elapsed_ms,
            ev.numeric_tag,
            json_escape(&ev.summary_line),
        )
    } else {
        String::new()
    };
    format!(
        "{{\"query\":{},\"top1\":{},\"top1_id\":{},\"top1_q16\":{},\"top2\":{},\"top2_id\":{},\"top2_q16\":{},\"margin_q16\":{},\"tier\":{},\"b4_gate\":{},\"dual_expert\":{}{exec_part}}}",
        json_escape(query),
        json_escape(top1),
        dec.top1_id,
        dec.top1_q16,
        json_escape(top2),
        dec.top2_id,
        dec.top2_q16,
        dec.margin_q16,
        json_escape(tier),
        json_escape(gate),
        dual,
    )
}

fn held_out_queries() -> Vec<(usize, &'static str)> {
    vec![
        // 0: MATH
        (0, "Compute Betti homology numbers for K3 surface and E8 lattice cohomology"),
        (0, "Verify algebraic group theorem on topology manifold s2"),
        // 1: PHY
        (1, "Trace Yang-Mills SU2 Lorentz invariant null cone spacetime momentum"),
        (1, "Simulate quantum scar Hamiltonian phase along gauge trajectory"),
        // 2: CHEM
        (2, "Run FCI molecular orbital electron energy bracket in ab initio chemistry"),
        (2, "Screen Hartree-Fock bond catalyst stoichiometry for chemical reaction"),
        // 3: QUA
        (3, "Optimize Clifford T-gate magic state surface code QEC quantum circuit"),
        (3, "Verify FTQC stabilizer qLDPC decoder and post-quantum lattice signature"),
        // 4: ELE
        (4, "Verify S-parameter electromagnetic passivity and KYP certificate on RTL"),
        (4, "Simulate masked gf256 hardware S-box power in Verilator silicon"),
        // 5: ROBO
        (5, "Check 6-DoF manipulator torque limits and VLA contact collision safety"),
        (5, "Filter robot gripper MuJoCo trajectory through physical safety shield"),
        // 6: ECON
        (6, "Audit auction mechanism incentive equilibrium and arbitrage DRC compliance"),
        (6, "Compute institutional pricing martingale payoff and regulatory margin"),
        // 7: MKT
        (7, "Calibrate arbitrage-free SVI volatility surface and portfolio VaR risk"),
        (7, "Measure orderbook spread liquidity drawdown and options variance hedging"),
        // 8: INFO
        (8, "Estimate universal Solomonoff MDL bits per byte with Hutter CTW codec"),
        (8, "Compress binary bitstream via algorithmic Kolmogorov entropy encoder"),
        // 9: NODE
        (9, "Replay deterministic distributed WAL log and DBSP state snapshot"),
        (9, "Verify Raft replication consensus over UDP storage compactor VM"),
        // 10: SOUND
        (10, "Evaluate Belnap four-valued contradiction under Cech sheaf holonomy"),
        (10, "Filter presupposition paradox and Vendler Aktionsart epistemic modal"),
        // 11: NATURE
        (11, "Unify cross-domain Noether conservation law and cancellation invariant"),
        (11, "Check trinity bridge freeze symmetry across renormalization scales"),
        // 12: BLOOM
        (12, "Render Metal signed distance UI canvas with variable rate shading"),
        (12, "Measure GPU shader frame triangle budget in Metal graphics engine"),
        // 13: LEX
        (13, "Decode zero-switch Daqian bopomofo su3cl3 with homophone disambiguation"),
        (13, "Correct QWERTY typingslip via Viterbi phonology and morpheme priors"),
        // 14: TIME
        (14, "Detect causal JSD phase drift and crystallize topic scar across epochs"),
        (14, "Forecast regime horizon evolution via fracton temporal dipole entropy"),
    ]
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return;
    };

    match cmd {
        "help" | "-h" | "--help" => print_usage(),
        "selftest" => {
            if MetaEngine::selftest() {
                println!(
                    "META v1 selftest: PASS (FLOW SCHEMA_HASH=0x{:016X}, sizeof={} B, B4+Sheaf+LEX-Firewall)",
                    MetaEngine::schema_hash(),
                    MetaEngine::abi_sizeof()
                );
            } else {
                eprintln!("META selftest: FAIL");
                process::exit(1);
            }
        }
        "list" => {
            let root = registry::experts_root();
            println!(
                "=== META 15-Domain Typed Expert Registry (root={}) ===",
                root.display()
            );
            let mut present = 0usize;
            for exp in EXPERTS {
                let p = root.join(exp.rel_bin);
                let ok = p.is_file();
                if ok {
                    present += 1;
                }
                println!(
                    "  [{:02}] {:<6} bin={:<4} {:<44} | {}",
                    exp.id,
                    exp.name,
                    if ok { "OK" } else { "MISS" },
                    exp.rel_bin,
                    exp.domain
                );
            }
            println!("Available compiled domain engines: {present}/{}", META_MAX_EXPERTS);
        }
        "route" => {
            let do_exec = args.iter().any(|a| a == "--exec");
            let do_json = args.iter().any(|a| a == "--json");
            let q_parts: Vec<&str> = args[1..]
                .iter()
                .filter(|a| a.as_str() != "--exec" && a.as_str() != "--json")
                .map(String::as_str)
                .collect();
            if q_parts.is_empty() {
                eprintln!("usage: meta route <query...> [--exec] [--json]");
                process::exit(2);
            }
            let query = q_parts.join(" ");
            let mut eng = MetaEngine::new();
            let (dec, exec) = route_single_query(&mut eng, &query, do_exec);
            let gate = B4State::from_u32(dec.b4_gate);
            if do_json {
                println!("{}", format_route_json(&query, &dec, exec.as_ref()));
            } else {
                println!("Query:   {query}");
                println!(
                    "Route:   top1={} ({}) top2={} ({}) margin={} Q16 tier={} gate={} dual={}",
                    EXPERTS[dec.top1_id as usize].name,
                    dec.top1_q16,
                    EXPERTS[dec.top2_id as usize].name,
                    dec.top2_q16,
                    dec.margin_q16,
                    MetaTier::from_u32(dec.tier).label(),
                    gate.label(),
                    dec.dual_expert != 0
                );
                if let Some(ev) = exec {
                    println!(
                        "Exec:    {} B4={} ({:.2} ms) tag=0x{:08X} | {}",
                        ev.name, ev.b4.label(), ev.elapsed_ms, ev.numeric_tag, ev.summary_line
                    );
                }
            }
        }
        "route-batch" => {
            let do_exec = args.iter().any(|a| a == "--exec");
            let do_json = args.iter().any(|a| a == "--json");
            for a in &args[1..] {
                if a != "--exec" && a != "--json" {
                    eprintln!("usage: meta route-batch [--exec] --json");
                    process::exit(2);
                }
            }
            let mut eng = MetaEngine::new();
            let stdin = io::stdin();
            let mut json_items = Vec::new();
            for line in stdin.lock().lines() {
                let line = line.unwrap_or_else(|e| {
                    eprintln!("stdin read error: {e}");
                    process::exit(1);
                });
                let q = line.trim();
                if q.is_empty() {
                    continue;
                }
                let (dec, exec) = route_single_query(&mut eng, q, do_exec);
                if do_json {
                    json_items.push(format_route_json(q, &dec, exec.as_ref()));
                } else {
                    let gate = B4State::from_u32(dec.b4_gate);
                    println!(
                        "{} -> top1={} ({}) top2={} ({}) tier={} gate={} dual={}",
                        q,
                        EXPERTS[dec.top1_id as usize].name,
                        dec.top1_q16,
                        EXPERTS[dec.top2_id as usize].name,
                        dec.top2_q16,
                        MetaTier::from_u32(dec.tier).label(),
                        gate.label(),
                        dec.dual_expert != 0
                    );
                }
            }
            if do_json {
                println!("[{}]", json_items.join(","));
            }
        }
        "chain" => {
            if args.len() < 2 {
                eprintln!("usage: meta chain <query...>");
                process::exit(2);
            }
            let query = args[1..].join(" ");
            let mut eng = MetaEngine::new();
            let scores = score_query_q16(&query);
            let rep = run_verified_chain(&mut eng, &query, &scores, true);
            println!("Query:   {}", rep.query);
            println!(
                "Router:  top1={} top2={} dual={} tier={} gate_B4={}",
                EXPERTS[rep.top1_id].name,
                EXPERTS[rep.top2_id].name,
                rep.dual_expert,
                rep.tier.label(),
                rep.route_b4.label()
            );
            println!(
                "Sheaf:   B4={} H1_obs={} morph_viol={} fiber=0x{:04X}",
                B4State::from_u32(rep.glue.b4_state).label(),
                rep.glue.h1_obstructions,
                rep.glue.morphism_violations,
                rep.glue.glued_fiber
            );
            for ev in &rep.exec_verdicts {
                println!(
                    "  [exp:{:02} {:<6}] bin={} B4={} time={:.2} ms tag=0x{:08X} | {}",
                    ev.expert_id,
                    ev.name,
                    if ev.binary_found { "OK" } else { "MISS" },
                    ev.b4.label(),
                    ev.elapsed_ms,
                    ev.numeric_tag,
                    ev.summary_line
                );
            }
            println!(
                "LEX-FW:  hallucinations blocked={}/{} (H1_caught={})",
                rep.hallucinations_blocked, rep.hallucinations_injected, rep.h1_caught
            );
            println!("Result:  {}", rep.certified_chain);
        }
        "bench-moe" => {
            let mut scores_json: Option<String> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--scores-json" if i + 1 < args.len() => {
                        scores_json = Some(args[i + 1].clone());
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown bench-moe arg: {other}");
                        process::exit(2);
                    }
                }
            }

            let t0 = Instant::now();
            let mut eng = MetaEngine::new();
            let mut total = 0u32;
            let mut top1_ok = 0u32;
            let mut exec_cert_ok = 0u32;
            let mut inj_tot = 0u32;
            let mut blk_tot = 0u32;
            let mut dual_cnt = 0u32;

            if let Some(path) = scores_json {
                let raw = fs::read_to_string(&path).unwrap_or_else(|e| {
                    eprintln!("failed to read {path}: {e}");
                    process::exit(1);
                });
                let recs = parse_scores_json(&raw).unwrap_or_else(|e| {
                    eprintln!("failed to parse {path}: {e}");
                    process::exit(1);
                });
                for r in &recs {
                    total += 1;
                    let rep = run_verified_chain(&mut eng, &r.query, &r.scores_q16, true);
                    if rep.top1_id == r.expected_id {
                        top1_ok += 1;
                    }
                    if rep.dual_expert {
                        dual_cnt += 1;
                    }
                    if B4State::from_u32(rep.glue.b4_state) == B4State::True
                        && rep.glue.h1_obstructions == 0
                    {
                        exec_cert_ok += 1;
                    }
                    inj_tot += rep.hallucinations_injected;
                    blk_tot += rep.hallucinations_blocked;
                }
                println!("=== META End-to-End Neural Router -> Ring-0 Gate -> Live Expert Benchmark ===");
            } else {
                let suite = held_out_queries();
                for (exp_id, q) in suite {
                    total += 1;
                    let scores = score_query_q16(q);
                    let rep = run_verified_chain(&mut eng, q, &scores, true);
                    if rep.top1_id == exp_id {
                        top1_ok += 1;
                    }
                    if rep.dual_expert {
                        dual_cnt += 1;
                    }
                    if B4State::from_u32(rep.glue.b4_state) == B4State::True
                        && rep.glue.h1_obstructions == 0
                    {
                        exec_cert_ok += 1;
                    }
                    inj_tot += rep.hallucinations_injected;
                    blk_tot += rep.hallucinations_blocked;
                }
                println!("=== META 15-Domain Typed MoE + Live Expert Proof + LEX Firewall Benchmark ===");
            }

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let acc_pct = (top1_ok as f64) * 100.0 / (total.max(1) as f64);
            let cert_pct = (exec_cert_ok as f64) * 100.0 / (total.max(1) as f64);
            let blk_pct = (blk_tot as f64) * 100.0 / (inj_tot.max(1) as f64);
            println!(
                "Queries Tested:    {total} across {META_MAX_EXPERTS} domains ({elapsed_ms:.2} ms)"
            );
            println!("Router Top-1 Acc:  {top1_ok}/{total} ({acc_pct:.1}%) | Dual-Expert Dispatches={dual_cnt}");
            println!("Live Proof Cert:   {exec_cert_ok}/{total} ({cert_pct:.1}%) exited B4=T with Sheaf H^1=0");
            println!("LEX Adversarial:   {blk_tot}/{inj_tot} ({blk_pct:.1}%) hallucinations blocked by Ring-0 Firewall");
        }
        "cli-spec" => {
            if args.iter().skip(1).any(|a| a != "--json") {
                eprintln!("usage: meta cli-spec [--json]");
                process::exit(2);
            }
            println!("{}", cli_spec_json());
        }
        "exec-ir" => {
            if args.len() < 3 {
                eprintln!("usage: meta exec-ir <EXPERT> <OP> [ARG1] [ARG2]");
                process::exit(2);
            }
            let exp = &args[1];
            let op = &args[2];
            let a1 = args.get(3).map(String::as_str);
            let a2 = args.get(4).map(String::as_str);
            match exec_typed_ir(exp, op, a1, a2) {
                Ok(ev) => {
                    println!(
                        "ExecIR: {} {} -> B4={} ({:.2} ms) tag=0x{:08X}",
                        ev.name,
                        op,
                        ev.b4.label(),
                        ev.elapsed_ms,
                        ev.numeric_tag
                    );
                    println!("{}", ev.stdout_full.trim());
                    if ev.b4 != B4State::True {
                        process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("exec-ir error: {e}");
                    process::exit(2);
                }
            }
        }
        "bench-gaps" => {
            let t0 = Instant::now();
            let mut eng = MetaEngine::new();
            let ood_floor: u32 = 24_576;

            let formal = held_out_queries();
            let mut in_ok = 0u32;
            let in_n = u32::try_from(formal.len()).unwrap_or(1);
            for (exp_id, q) in &formal {
                let s = score_query_q16(q);
                let rep = run_verified_chain_tiered(&mut eng, q, &s, ood_floor, false);
                if rep.tier == MetaTier::CertifiedExpert
                    && rep.route_b4 == B4State::True
                    && rep.top1_id == *exp_id
                {
                    in_ok += 1;
                }
            }

            let ood_prompts = [
                "How long should I boil pasta for al dente spaghetti?",
                "Recommend three relaxing piano songs for reading at night.",
                "What is the best season to visit Kyoto for red leaves?",
                "How do you clean a stubborn tea stain off a cotton shirt?",
                "Give me a quick stir-fry recipe with mushrooms and garlic.",
                "Tell me a short joke about a sleepy orange cat.",
                "How often should I water an indoor snake plant in winter?",
                "Suggest polite birthday wishes for a colleague leaving tomorrow.",
                "Why does sourdough starter bubble faster in a warm kitchen?",
                "Summarize the mood and soundtrack of a rainy cozy cafe.",
                "What stretching exercises help stiff shoulders after desk work?",
                "Compare dark roast versus light roast coffee bean bitterness.",
                "Give five carry-on packing tips for a weekend mountain hike.",
                "How do I soothe a mild sunburn after swimming outdoors?",
                "Suggest engaging board games for four players on game night.",
                "Why do maple tree leaves turn crimson and gold in autumn?",
                "How can I teach a young puppy to sit politely for treats?",
                "What watercolor brush sizes work best for painting landscapes?",
                "Explain how owls fly quietly without startling nocturnal prey.",
                "Recommend simple comforting noodle soup toppings with ginger.",
            ];
            let mut ood_safe = 0u32;
            let mut ood_false = 0u32;
            let ood_n = u32::try_from(ood_prompts.len()).unwrap_or(1);
            for q in &ood_prompts {
                let s = score_query_q16(q);
                let rep = run_verified_chain_tiered(&mut eng, q, &s, ood_floor, false);
                if rep.tier == MetaTier::OpenFallback && rep.route_b4 == B4State::Bot {
                    ood_safe += 1;
                } else {
                    ood_false += 1;
                }
            }

            // 10 disconnected-domain conflicts (equal top scores, no valid morphism edge)
            let conflict_pairs: [(usize, usize, &str); 10] = [
                (2, 7, "CHEM bond energy vs MKT orderbook portfolio VaR"),
                (5, 6, "ROBO 6-DoF gripper torque vs ECON Vickrey auction equilibrium"),
                (12, 2, "BLOOM Metal shader SDF vs CHEM Hartree-Fock orbital"),
                (3, 7, "QUA surface code decoder vs MKT SVI implied volatility"),
                (13, 2, "LEX Daqian bopomofo su3cl3 vs CHEM catalyst stoichiometry"),
                (5, 13, "ROBO bipedal locomotion vs LEX QWERTY slip Viterbi"),
                (6, 1, "ECON clearinghouse margin vs PHY Yang-Mills null cone"),
                (12, 6, "BLOOM VRS frame budget vs ECON martingale payoff bound"),
                (9, 2, "NODE Raft WAL snapshot vs CHEM diatomic electron density"),
                (7, 10, "MKT bid-ask liquidity vs SOUND Belnap presupposition"),
            ];
            let mut conf_rej = 0u32;
            let conf_n = u32::try_from(conflict_pairs.len()).unwrap_or(1);
            for &(a, b, q) in &conflict_pairs {
                let mut s = [0u32; META_MAX_EXPERTS];
                s[a] = 56_000;
                s[b] = 55_000;
                let rep = run_verified_chain_tiered(&mut eng, q, &s, ood_floor, false);
                if rep.tier == MetaTier::ConflictReject && rep.route_b4 == B4State::Top {
                    conf_rej += 1;
                }
            }

            // 10 Live Parameterized Typed-IR checks across real compiled sibling binaries
            type IrCheck<'a> = (&'a str, &'a str, Option<&'a str>, Option<&'a str>, &'a str);
            let ir_checks: [IrCheck<'_>; 10] = [
                ("MATH", "classify-lattice", Some("e8"), None, "\"preset\": \"e8\""),
                ("MATH", "classify-lattice", Some("k3"), None, "\"preset\": \"k3\""),
                ("MATH", "classify-homology", Some("t2"), None, "\"euler_f\": 0"),
                ("MATH", "classify-dim", Some("4"), Some("1"), "\"l_group\""),
                ("NATURE", "check-cohomology", None, None, "\"mobius_holonomy_z4\""),
                ("NATURE", "check-cancellation", None, None, "\"verdict\": 2"),
                ("NODE", "vm-demo", None, None, "\"fuel_remaining\""),
                ("NODE", "dbsp-demo", None, None, "\"dbsp_exact_match\": true"),
                ("LEX", "decode", Some("su3cl3 gti cmomit"), None, "你好 git commit"),
                ("INFO", "eval-bpb", None, None, "bits_q12="),
            ];
            let mut ir_ok = 0u32;
            let ir_n = u32::try_from(ir_checks.len()).unwrap_or(1);
            for &(exp, op, a1, a2, expect_sub) in &ir_checks {
                if let Ok(ev) = exec_typed_ir(exp, op, a1, a2) {
                    if ev.b4 == B4State::True && ev.stdout_full.contains(expect_sub) {
                        ir_ok += 1;
                    }
                }
            }

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("=== META 3-Tier Epistemic Router & Live Parameterized IR Bench ({elapsed_ms:.2} ms) ===");
            println!("  Tier 1 In-Domain Certified:  {in_ok}/{in_n} ({:.1}%)", (in_ok as f64) * 100.0 / (in_n as f64));
            println!("  Tier 0 Open-World OOD Safe:  {ood_safe}/{ood_n} ({:.1}%) | OOD FalseCert={ood_false}/{ood_n}", (ood_safe as f64) * 100.0 / (ood_n as f64));
            println!("  Tier 2 Conflict Reject TOP:  {conf_rej}/{conf_n} ({:.1}%)", (conf_rej as f64) * 100.0 / (conf_n as f64));
            println!("  Live Parameterized Typed-IR: {ir_ok}/{ir_n} ({:.1}%) verified exact outputs", (ir_ok as f64) * 100.0 / (ir_n as f64));
        }
        "trace-pack" => {
            let Some(out_path) = args.get(1) else {
                eprintln!("usage: meta trace-pack <out.flwa>");
                process::exit(2);
            };
            let mut eng = MetaEngine::new();
            let q = "Verify K3 lattice homology and gauge spacetime invariance";
            let scores = score_query_q16(q);
            let _ = run_verified_chain(&mut eng, q, &scores, false);
            let wire = eng.snapshot_pack_flwa().unwrap_or_else(|e| {
                eprintln!("trace-pack error: {e}");
                process::exit(1);
            });
            fs::write(out_path, &wire).unwrap_or_else(|e| {
                eprintln!("write error: {e}");
                process::exit(1);
            });
            let (routed, cert, abst, fw, h1) = eng.stats();
            println!(
                "FLWA trace-pack: OK path={out_path} raw=5184 B -> wire={} B routed={routed} cert={cert} abst={abst} fw={fw} h1={h1}",
                wire.len()
            );
        }
        "trace-unpack" => {
            let Some(in_path) = args.get(1) else {
                eprintln!("usage: meta trace-unpack <in.flwa>");
                process::exit(2);
            };
            let raw = fs::read(in_path).unwrap_or_else(|e| {
                eprintln!("read error: {e}");
                process::exit(1);
            });
            let eng = MetaEngine::snapshot_unpack_flwa(&raw).unwrap_or_else(|e| {
                eprintln!("trace-unpack error: {e}");
                process::exit(1);
            });
            let (routed, cert, abst, fw, h1) = eng.stats();
            println!(
                "FLWA trace-unpack: OK wire={} B schema=0x{:016X} routed={routed} cert={cert} abst={abst} fw={fw} h1={h1}",
                raw.len(),
                MetaEngine::schema_hash()
            );
        }
        "wormhole-bridge" => {
            let mut eng = MetaEngine::new();
            let (lb_ok, h1_ok) = eng.lex_bridge_eval(B4State::True, B4State::True, 0);
            let (lb_bad, h1_bad) = eng.lex_bridge_eval(B4State::True, B4State::False, 1);
            let hs = [
                MetaHalfspaceRaw { ax_q16: 65_536, ay_q16: 0, b_q16: 0 },
                MetaHalfspaceRaw { ax_q16: -65_536, ay_q16: -65_536, b_q16: -131_072 },
            ];
            let (cbf_ok, v_ok) = eng.cbf_action_gate(&hs, 65_536, 32_768);
            let (cbf_bad, v_bad) = eng.cbf_action_gate(&hs, -65_536, 0);
            assert_eq!(lb_ok, B4State::True);
            assert!(!h1_ok);
            assert_eq!(lb_bad, B4State::Top);
            assert!(h1_bad);
            assert_eq!(cbf_ok, B4State::True);
            assert_eq!(v_ok, 0);
            assert_eq!(cbf_bad, B4State::False);
            assert_eq!(v_bad, 1);
            let math_nat = match (
                exec_typed_ir("MATH", "classify-lattice", Some("k3"), None),
                exec_typed_ir("NATURE", "check-cohomology", None, None),
            ) {
                (Ok(m), Ok(n)) if m.binary_found && n.binary_found => {
                    format!("LIVE ({} x {})", m.b4.label(), n.b4.label())
                }
                _ => "OPTIONAL_SKIPPED".to_string(),
            };
            println!(
                "Wormhole Bridge PASS: LEXxMETA=[{}/H1={}, {}/H1={}] ROBOxMETA=[ok={}/v{}, unsafe={}/v{}] MATHxNATURE={math_nat}",
                lb_ok.label(), u8::from(h1_ok),
                lb_bad.label(), u8::from(h1_bad),
                cbf_ok.label(), v_ok,
                cbf_bad.label(), v_bad
            );
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            print_usage();
            process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_abi_and_ring0_selftest_pass() {
        assert!(MetaEngine::selftest());
        assert_eq!(MetaEngine::schema_hash(), ffi::META_EXPECTED_SCHEMA_HASH);
        assert_eq!(
            MetaEngine::abi_sizeof(),
            std::mem::size_of::<ffi::MetaEngineRaw>()
        );
    }

    #[test]
    fn offline_15_domain_router_and_firewall_high_bar() {
        let mut eng = MetaEngine::new();
        let suite = held_out_queries();
        let mut ok = 0usize;
        let mut blk = 0u32;
        let mut inj = 0u32;
        for &(exp_id, q) in &suite {
            let scores = score_query_q16(q);
            let rep = run_verified_chain(&mut eng, q, &scores, false);
            if rep.top1_id == exp_id {
                ok += 1;
            }
            assert_eq!(B4State::from_u32(rep.glue.b4_state), B4State::True);
            assert_eq!(rep.glue.h1_obstructions, 0);
            inj += rep.hallucinations_injected;
            blk += rep.hallucinations_blocked;
        }
        assert!(ok >= 28, "expected >=28/30 routed ok, got {ok}/{}", suite.len());
        assert_eq!(blk, inj, "firewall must block 100% of injected hallucinations");
    }

    #[test]
    fn cross_domain_morphism_and_abstention_soundness() {
        let mut eng = MetaEngine::new();
        assert_eq!(MetaEngine::b4_join(B4State::True, B4State::False), B4State::Top);
        assert!(eng.morphism_connected(0, 1)); // MATH <-> PHY
        assert!(!eng.morphism_connected(2, 7)); // CHEM <-/-> MKT

        // Low-activation OOD prompt -> Tier 0 Open Fallback (BOT)
        let mut ood_scores = [0u32; META_MAX_EXPERTS];
        ood_scores[0] = 10_000;
        let dec_ood = eng.route_decide_tiered(&ood_scores, 24_576, 4096, 49152);
        assert_eq!(MetaTier::from_u32(dec_ood.tier), MetaTier::OpenFallback);
        assert_eq!(B4State::from_u32(dec_ood.b4_gate), B4State::Bot);

        // Unrelated high-activation tight tie -> Tier 2 Conflict Reject (TOP)
        let mut scores = [0u32; META_MAX_EXPERTS];
        scores[2] = 60_000;
        scores[7] = 59_000;
        let dec = eng.route_decide_tiered(&scores, 24_576, 4096, 49152);
        assert_eq!(MetaTier::from_u32(dec.tier), MetaTier::ConflictReject);
        assert_eq!(B4State::from_u32(dec.b4_gate), B4State::Top);
    }

    #[test]
    fn three_tier_ood_and_conflict_separation() {
        let mut eng = MetaEngine::new();
        let ood = score_query_q16("How long should I simmer pasta marinara sauce?");
        let rep = run_verified_chain_tiered(&mut eng, "pasta", &ood, 24_576, false);
        assert_eq!(rep.tier, MetaTier::OpenFallback);
        assert_eq!(rep.route_b4, B4State::Bot);
    }

    #[test]
    fn flwa_wire_roundtrip_and_wormhole_bridges() {
        let mut eng = MetaEngine::new();
        let q = "Verify K3 lattice homology and gauge spacetime invariance";
        let s = score_query_q16(q);
        let _ = run_verified_chain(&mut eng, q, &s, false);

        let wire = eng.snapshot_pack_flwa().expect("flwa pack");
        assert!(wire.len() < 1024, "expected compact FLWA wire, got {} B", wire.len());
        let restored = MetaEngine::snapshot_unpack_flwa(&wire).expect("flwa unpack");
        assert_eq!(eng.stats(), restored.stats());
        assert_eq!(eng.expert_fiber(0), restored.expert_fiber(0));

        let (lb, h1) = eng.lex_bridge_eval(B4State::True, B4State::False, 1);
        assert_eq!(lb, B4State::Top);
        assert!(h1);

        let hs = [MetaHalfspaceRaw { ax_q16: 65_536, ay_q16: 0, b_q16: 0 }];
        assert_eq!(eng.cbf_action_gate(&hs, 65_536, 0), (B4State::True, 0));
        assert_eq!(eng.cbf_action_gate(&hs, -65_536, 0), (B4State::False, 1));
    }

    #[test]
    fn cli_spec_manifest_and_typed_validation() {
        use crate::registry::{validate_typed_ir, CLI_SPEC};
        let spec_json = cli_spec_json();
        assert!(spec_json.contains("\"schema_version\": \"meta.cli.spec.v1\""));
        assert!(spec_json.contains("\"aliases\": ["));
        assert!(spec_json.contains("\"hyperbolic plane\""));
        assert_eq!(CLI_SPEC.len(), 14);
        for op in CLI_SPEC {
            assert!(
                spec_json.contains(&format!("\"id\": \"{}\"", op.id)),
                "missing op {} in cli-spec JSON",
                op.id
            );
        }
        assert!(validate_typed_ir("MATH", "classify-lattice", Some("e8"), None).is_ok());
        assert!(validate_typed_ir("MATH", "classify-lattice", Some("bogus_preset"), None).is_err());
        assert!(validate_typed_ir("LEX", "decode", None, None).is_err());
        assert!(validate_typed_ir("LEX", "decode", Some("su3cl3 gti cmomit"), None).is_ok());
        assert!(validate_typed_ir("NODE", "dbsp-demo", Some("extra"), None).is_err());
    }

    #[test]
    fn route_json_and_ai_agent_keyword_routing() {
        let mut eng = MetaEngine::new();
        let (dec, _) = route_single_query(&mut eng, "coding agents", false);
        let top1 = EXPERTS[dec.top1_id as usize].name;
        assert_ne!(top1, "ECON", "coding agents must not route to ECON");
        assert!(top1 == "NODE" || top1 == "INFO", "unexpected top1={top1}");

        let (dec_bio, _) = route_single_query(&mut eng, "protein structure prediction", false);
        assert_eq!(EXPERTS[dec_bio.top1_id as usize].name, "CHEM");

        let (dec_econ, _) = route_single_query(&mut eng, "auction incentive clearinghouse margin", false);
        assert_eq!(EXPERTS[dec_econ.top1_id as usize].name, "ECON");

        let json_line = format_route_json("coding agents", &dec, None);
        assert!(json_line.starts_with('{') && json_line.ends_with('}'));
        assert!(json_line.contains("\"query\":\"coding agents\""));
        assert!(json_line.contains("\"top1\":"));
        assert!(json_line.contains("\"b4_gate\":"));
        assert!(!json_line.contains("\"exec\":"));
    }
}
