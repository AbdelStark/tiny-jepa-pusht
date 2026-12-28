#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/python"
if command -v uv >/dev/null 2>&1; then
  uv sync --extra dev --extra train
else
  python3 -m pip install -e ".[dev,train]"
fi
python3 "$ROOT/python/scripts/export_smoke.py"
cd "$ROOT/rust"
cargo test
cargo build --release
rustup target add wasm32-unknown-unknown >/dev/null
cargo build --release --target wasm32-unknown-unknown
cp "$ROOT/rust/target/wasm32-unknown-unknown/release/jepa_pusht.wasm" "$ROOT/web/jepa_pusht.wasm"
cd "$ROOT"
python3 "$ROOT/python/scripts/parity_check.py"
