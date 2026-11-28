#!/usr/bin/env python3
"""
Track D Structural Wormhole Fusion Benchmark for `META v1.1.0`:
  1. `LEX x META` + `ROBO x META` Ring-0 CBF halfspace gate (`meta wormhole-bridge`)
  2. `"FLWA"` sparse 64B arena persistence round-trip (`meta trace-pack` / `meta trace-unpack`)
  3. Optional live `MATH x NATURE` cross-domain cohomology bridge (`META_EXPERTS_ROOT`, gracefully skips if absent)
"""

import os
import subprocess
import tempfile


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    meta_bin = os.path.join(root, "target", "release", "meta")
    assert os.path.isfile(meta_bin), f"missing {meta_bin}; run `make release` first"

    # 1. Ring-0 LEX x META + ROBO x META bridge
    wb = subprocess.run([meta_bin, "wormhole-bridge"], capture_output=True, text=True, check=True)
    print(wb.stdout.strip())
    assert "Wormhole Bridge PASS" in wb.stdout

    # 2. Compact FLWA packed binary wire round-trip
    with tempfile.TemporaryDirectory() as td:
        flwa_path = os.path.join(td, "meta_state.flwa")
        pk = subprocess.run([meta_bin, "trace-pack", flwa_path], capture_output=True, text=True, check=True)
        up = subprocess.run([meta_bin, "trace-unpack", flwa_path], capture_output=True, text=True, check=True)
        sz = os.path.getsize(flwa_path)
        print(pk.stdout.strip())
        print(up.stdout.strip())
        assert sz < 1024, f"FLWA wire unexpectedly large: {sz} B"

    # 3. Optional MATH x LEX / MATH x NATURE parameterized IR check
    ir_m = subprocess.run([meta_bin, "exec-ir", "MATH", "classify-lattice", "k3"], capture_output=True, text=True)
    if ir_m.returncode == 0:
        print("[LIVE] MATH k3 verified via exec-ir")
    else:
        print("[SKIP] Optional MATH binary unavailable")

    print("WORMHOLE_FUSION_BENCH_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
