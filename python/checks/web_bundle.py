"""Verify the checked-in demo or refresh the receipt for a freshly built module."""

import argparse
from pathlib import Path

from jepa_pusht.bundle import refresh, validate_bundle
from jepa_pusht.provenance import resolve_root

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path)
    args = parser.parse_args()
    root = resolve_root(Path.cwd())
    if args.module:
        refresh(root, args.module)
    item = validate_bundle(root / "web", root=root)
    print(f"Verified {item['status']} demo with model {item['model']['sha256']}")
