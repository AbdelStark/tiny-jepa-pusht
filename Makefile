# Run `make check` for routine review or `make review` for all local CI checks.
.DEFAULT_GOAL := help
SHELL := bash
RUN := cd python && uv run --frozen
CLI := $(RUN) jepa-pusht
MODEL ?= z96_int8
demo: MODEL = z96_motion
TASKS ?= official
WASM := rust/target/wasm32-unknown-unknown/release/jepa_pusht.wasm

.PHONY: help setup setup-core native wasm lint lint-python lint-rust lint-web types abi test test-python test-rust \
        parity e2e evidence check review bench docs package release-check \
        data labels train export eval freeze adapt replay-motion screen-motion demo gate report serve

help: ## List targets
	@grep -hE '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 14

setup: setup-core ## Provision the core, browser tests and isolated source checker
	npm ci
	npm ci --prefix tools --ignore-scripts

setup-core: ## Install the Python environment and the WASM target
	@echo 'Reference: Python 3.12.16, uv 0.14.0 and the pinned Rust toolchain'
	cd python && uv lock --check && uv sync --frozen
	cd python && uv run --frozen python -c "import imageio.v3, shapely.geometry, pygame, pymunk, cv2, torch, transformers"
	rustup target add wasm32-unknown-unknown

native: ## Build the native planner (cdylib and CLI)
ifeq ($(shell uname -s),Darwin)
	# Exclude build paths before the linker derives the CLI UUID. Keep library flags unchanged.
	cd rust && cargo build --release --locked --lib
	cd rust && cargo rustc --release --locked --bin jepa-plan -- -C link-arg=-Wl,-S
else
	cd rust && cargo build --release --locked
endif

wasm: ## Build the browser runtime into web/
	cd rust && RUSTFLAGS="-C target-feature=+simd128 -C strip=symbols" cargo build --release --locked --lib --target wasm32-unknown-unknown
	$(RUN) python checks/web_bundle.py --module ../$(WASM)

lint: lint-python lint-rust lint-web ## Check formatting and lint all three languages

lint-python: ## Check Python sources and stubs
	$(RUN) ruff check .
	$(RUN) ruff format --check .

lint-rust: ## Check native formatting and compile all targets with warnings denied
	cd rust && cargo fmt --check && cargo clippy --release --locked --all-targets -- -D warnings

lint-web: ## Check browser and test JavaScript without downloading tools
	tools/node_modules/.bin/biome ci --error-on-warnings web tests

types: ## Strict package and public example types, plus producer interface checks
	$(RUN) mypy
	$(RUN) stubtest --mypy-config-file pyproject.toml jepa_pusht.{labels,render,teacher}

abi: native ## Compile, link and execute the public C interface
	mkdir -p build
	$(CC) -std=c11 -Wall -Wextra -Werror -I rust/include tests/abi.c -Lrust/target/release -Wl,-rpath,"$(CURDIR)/rust/target/release" -ljepa_pusht -o build/abi
	./build/abi

test-python: native ## Python tests
	$(RUN) pytest -q

test-rust: ## Rust tests
	cd rust && cargo test --release --locked

test: test-python test-rust abi ## Unit tests and C ABI checks

parity: native ## Compare full plan records on all hosts and reject malformed graphs
	$(RUN) python checks/parity.py
	node tests/runtime.mjs
	node tests/session.mjs
	node tests/parity.mjs

e2e: native ## Drive both pages in Chromium and verify all paired simulator replays
	node tests/e2e.cjs
	$(RUN) python -m checks.replays
	node tests/replays.mjs

bench: native ## Time the fixed control and any registered candidate in fresh processes
	$(RUN) python -m checks.bench

evidence: ## Validate present research records, including partial candidates
	$(RUN) python -m checks.evidence
	$(RUN) python checks/web_bundle.py

docs: native ## Check local links and replay the documented example into build/docs
	$(RUN) python -m checks.docs

package: native docs evidence ## Stage and test archives without publishing
	$(RUN) python -m checks.package

review: check ## Rebuild the module, replay both pages and verify local archives
	$(MAKE) wasm
	git diff --exit-code -- web/
	$(MAKE) parity e2e package

release-check: review ## Require approved release assets, measurements and installed replay
	$(RUN) python -m checks.release

check: lint types test parity docs evidence ## Offline development checks (release evidence has a separate gate)

data: ## Download and verify the expert data and teacher (160 MB)
	$(CLI) data

labels: ## Render frames and label them with the teacher (resumable)
	$(CLI) label --shards $(or $(SHARDS),36)

train: ## Train and quantize python/configs/$(MODEL).toml
	$(CLI) train configs/$(MODEL).toml --shards $(or $(SHARDS),36)

export: ## Write models/$(MODEL).jepa
	$(CLI) export $(MODEL) $(if $(CEM),--cem $(CEM))

eval: native ## Closed-loop evaluation: MODEL=<name|teacher|no-op> TASKS=<official|dev|test>
	$(CLI) eval $(MODEL) --tasks $(TASKS)

freeze: parity evidence ## Write the policy for the clean measured dev candidate before test
	$(RUN) python -m checks.candidate freeze

adapt: native ## Rebuild and compare the motion graph from local v1.0 labels and checkpoints
	$(RUN) python -m checks.adapt

screen-motion: ## Recreate the 950 episode selection and exact endpoint exclusions from private labels
	$(RUN) python -m checks.motion_tasks

replay-motion: native ## Re-run the released controllers and controls on both motion cohorts
	$(RUN) python -m checks.replay_motion --controls

demo: native ## Stage the motion model (or MODEL=...) and regenerate full plan fixtures
	$(CLI) demo $(MODEL)
	$(CLI) fixture

gate: ## Check the original decision and paired motion study
	$(CLI) gate
	$(RUN) python -m checks.evidence

report: ## Regenerate the README tables and figures from results/
	$(CLI) report
	$(RUN) python -m checks.candidate retain

serve: ## Serve the demo on http://localhost:8080
	python3 -m http.server 8080 --bind 127.0.0.1 --directory web
