import argparse
import json
from pathlib import Path

from .evaluate import evaluate, gate


def main():
    parser = argparse.ArgumentParser(description="Run a local hybrid retrieval benchmark")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--mode", choices=["bm25", "char", "hybrid"], default="hybrid")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args()
    try:
        data = json.loads(args.dataset.read_text(encoding="utf-8"))
        report = evaluate(data["documents"], data["cases"], args.mode, args.k)
        problems = gate(report, json.loads(args.baseline.read_text()), args.tolerance) if args.baseline else []
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"invalid benchmark: {exc}\n")
    print(json.dumps({**report, "gate_failures": problems}, indent=2, ensure_ascii=False))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
