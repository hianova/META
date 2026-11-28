#!/usr/bin/env python3
"""
Gap 2 Explicit 16th OOD Prototype Oracle Validator.
Verifies `router/results_gap_stress_m1.json` contrastive OOD separation vs baseline.
"""

import json
import os
import subprocess
import sys


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_path = os.path.join(root, "router", "results_gap_stress_m1.json")
    bench_py = os.path.join(root, "router", "gap_stress_bench.py")

    if "--rerun" in sys.argv or not os.path.isfile(res_path):
        subprocess.run([sys.executable, bench_py], check=True)

    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    bf16 = next(r for r in data["gap2_ood_separation"] if r["regime"] == "BF16")
    base_false = bf16["ood_false_cert_rate"]
    ood16_false = bf16["ood16_false_cert_rate"]
    print(
        f"[GAP2-ORACLE] BF16 baseline: AUROC={bf16['indom_vs_ood_auroc']:.3f} FalseCert={100*base_false:.1f}% | "
        f"16th-OOD-Proto: AUROC={bf16['ood16_auroc']:.3f} FalseCert={100*ood16_false:.1f}%"
    )
    assert bf16["ood16_auroc"] >= bf16["indom_vs_ood_auroc"], "Expected 16th OOD prototype AUROC >= baseline"
    assert ood16_false <= base_false, "Expected 16th OOD prototype false-cert <= baseline"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
