#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jepa_pusht.smoke import export_smoke


def main() -> None:
    repo = ROOT.parent
    targets = [
        repo / "fixtures" / "smoke.jepa",
        repo / "web" / "smoke.jepa",
    ]
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = export_smoke(str(path), bits=8, with_proposal=True)
        print(f"{path} {len(blob)} bytes")


if __name__ == "__main__":
    main()
