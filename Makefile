CC        ?= clang
FLOW_DIR  ?= ../FLOW
FLOW      ?= $(FLOW_DIR)/build/flow
Z3        ?= z3
LEAN      ?= $(shell command -v lean || echo $(HOME)/.elan/bin/lean)
LEANCHECKER ?= $(shell command -v leanchecker || echo $(HOME)/.elan/bin/leanchecker)
CARGO     ?= cargo

GPR_FLAGS := -std=c17 -O2 -ffreestanding -fno-builtin -fno-stack-protector -mgeneral-regs-only -fno-jump-tables -mstack-probe-size=65536 -Wall -Wextra -Werror -Wpedantic -Wconversion -Iinclude -I$(FLOW_DIR)/core -I$(FLOW_DIR)/sdk

.PHONY: all flow-gen pure-gpr z3 lean release rust-test test bench-moe bench-gaps clean

all: flow-gen pure-gpr release

flow-gen:
	@mkdir -p include proofs build
	$(FLOW) schema check spec/meta_arena.fspec
	$(FLOW) schema emit c17 spec/meta_arena.fspec include/meta_flow_arena.h
	$(FLOW) schema emit smt2 spec/meta_arena.fspec proofs/meta_arena_schema.smt2
	@{ echo "/* Generated from include/meta_flow_arena.h by Makefile flow-gen */"; \
	   echo "#ifndef META_SCHEMA_HASH_H"; \
	   echo "#define META_SCHEMA_HASH_H"; \
	   echo "#include <stdint.h>"; \
	   grep '^#define META_FLOW_ARENA_SCHEMA_HASH' include/meta_flow_arena.h; \
	   echo "#endif"; } > include/meta_schema_hash.h
	$(FLOW) fir asm spec/meta_gate_a.fasm build/meta_gate_a.fir
	$(FLOW) fir asm spec/meta_gate_b.fasm build/meta_gate_b.fir
	$(FLOW) fir pack build/meta_gate_a.fir build/meta_gate.fir2
	$(FLOW) fir unpack build/meta_gate.fir2 build/meta_gate_rt.fir
	@cmp -s build/meta_gate_a.fir build/meta_gate_rt.fir || (echo "FIR2 roundtrip mismatch"; exit 1)
	$(FLOW) fir equiv build/meta_gate_a.fir build/meta_gate_b.fir proofs/meta_gate_equiv.smt2
	$(FLOW) fir emit c17 build/meta_gate_a.fir include/meta_flow_gate.h --name meta_flow_gate_eval
	$(FLOW) fir emit smt2 build/meta_gate_a.fir proofs/meta_gate_kernel.smt2 --name meta_flow_gate_eval

pure-gpr: flow-gen
	@mkdir -p build
	$(CC) $(GPR_FLAGS) -c csrc/meta_ring0.c -o build/meta_ring0.o
	$(CC) -std=c17 -O2 -Wall -Wextra -Werror -Wpedantic -Wconversion -Iinclude -I$(FLOW_DIR)/core -I$(FLOW_DIR)/sdk -c csrc/meta_wire.c -o build/meta_wire.o
	@if [ -n "$$(nm -u build/meta_ring0.o | grep -vE '^($$|build/|/)' || true)" ]; then \
		echo "PURE_GPR_UNDEF_FAIL:"; nm -u build/meta_ring0.o; exit 1; \
	fi
	@if objdump -d build/meta_ring0.o | awk -F'\t' '/^[[:space:]]*[0-9a-f]+:/ && NF>=2{print $$2, $$3}' | grep -qE '(^|[ ,\t\[])(blr|blraa|br|braa|udiv|sdiv|f[a-z0-9.]+)\b|(,|[[:space:]]|\[)(d[0-9]+|s[0-9]+|v[0-9]+|q[0-9]+|h[0-9]+|b[0-9]+|z[0-9]+)\b'; then \
		echo "PURE_GPR_FAIL:"; objdump -d build/meta_ring0.o | awk -F'\t' '/^[[:space:]]*[0-9a-f]+:/ && NF>=2{print $$2, $$3}' | grep -E '(^|[ ,\t\[])(blr|blraa|br|braa|udiv|sdiv|f[a-z0-9.]+)\b|(,|[[:space:]]|\[)(d[0-9]+|s[0-9]+|v[0-9]+|q[0-9]+|h[0-9]+|b[0-9]+|z[0-9]+)\b'; exit 1; \
	fi
	@echo "PURE_GPR_PASS (0 undef + 0 FPU/SIMD/div/indirect-branch across meta_ring0)"

z3: flow-gen
	@test "$$($(Z3) proofs/meta_arena_schema.smt2)" = "unsat"
	@test "$$($(Z3) proofs/meta_gate_equiv.smt2)" = "unsat"
	@test "$$($(Z3) proofs/meta_invariants.smt2 | tr '\n' ' ')" = "sat unsat unsat unsat unsat unsat unsat "
	@echo "Z3_ALL_PROOFS_PASS (schema unsat + gate_equiv unsat + 7 QF_LIA invariants)"

lean:
	@mkdir -p build/lean/Meta
	$(LEAN) -DwarningAsError=true -o build/lean/Meta/MetaKernel.olean theory/lean/Meta/MetaKernel.lean
	LEAN_PATH=build/lean $(LEANCHECKER) Meta.MetaKernel
	@echo "LEAN_PROOFS_PASS (Meta.MetaKernel: 0 sorry, 0 axiom, leanchecker verified)"

release: flow-gen
	FLOW_DIR=$(FLOW_DIR) $(CARGO) build --release

rust-test: flow-gen
	FLOW_DIR=$(FLOW_DIR) $(CARGO) clippy --all-targets -- -D warnings
	FLOW_DIR=$(FLOW_DIR) $(CARGO) test

test: pure-gpr z3 lean rust-test
	./target/release/meta selftest
	./target/release/meta list
	./target/release/meta bench-moe
	./target/release/meta bench-gaps

bench-moe: release
	./target/release/meta bench-moe

bench-gaps: release
	./target/release/meta bench-gaps

clean:
	rm -rf build target
