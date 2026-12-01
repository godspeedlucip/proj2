"""Command-line entry point for the PICCS reproduction."""
import argparse
from decimal import Decimal
from pathlib import Path

from .cases import inspect_case
from .io import load_json


def numeric_range(spec):
    try:
        if ":" not in spec:
            return [float(Decimal(x)) for x in spec.split(",")]
        lo, hi, step = (Decimal(x) for x in spec.split(":"))
        if not (0 <= lo <= hi <= 1 and step > 0 and (hi-lo) / step <= 1000):
            raise ValueError
        values = []
        while lo <= hi:
            values.append(float(lo))
            lo += step
        return values
    except ArithmeticError as exc:
        raise ValueError(f"invalid alpha range {spec}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect", help="validate case and write its global view list")
    p.add_argument("--case", choices=["real", "sim-round5", "phantom"], required=True)
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    gate = p.add_mutually_exclusive_group()
    gate.add_argument("--mapping", type=Path)
    gate.add_argument("--ecg", type=Path, help="JSON with view_times_s, r_peaks_s and optional bins")
    p = sub.add_parser("baseline", help="compare original-grid FDK to existing output TIFFs")
    p.add_argument("--case", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("phantom", help="run known-motion and CUDA operator diagnostics")
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("reconstruct", help="reconstruct or resume the selected products")
    p.add_argument("--case", required=True, type=Path)
    p.add_argument("--protocol", choices=["all", "every5"], default="all")
    p.add_argument("--methods", default="prior,fdk,tv,piccs")
    p.add_argument("--phases", default="all")
    p.add_argument("--alphas", type=numeric_range)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--no-device-monitor", action="store_true")
    p = sub.add_parser("evaluate", help="evaluate only independently verified references or held-out rays")
    p.add_argument("--case", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--alpha-run", type=Path)
    p.add_argument("--holdout-run", type=Path)
    p.add_argument("--verify-reference", action="store_true")
    p.add_argument("--roi", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("workflow", help="execute or resume the frozen two-case experiment")
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--out", default=Path("runs"), type=Path)
    p.add_argument("--config-dir", default=Path("configs"), type=Path)
    p = sub.add_parser("summary", help="refresh the local summary from available results")
    p.add_argument("--out", default=Path("runs"), type=Path)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        print(inspect_case(args.case, args.data_root, args.out, mapping=args.mapping,
                           ecg=load_json(args.ecg) if args.ecg else None))
    elif args.command == "baseline":
        from .fdk import check_baselines
        return 0 if check_baselines(load_json(args.case), args.out)["passed"] else 1
    elif args.command == "phantom":
        from .phantom import diagnose_phantom
        result = diagnose_phantom(args.out)
        print(result)
        return 0 if result["passed"] else 1
    elif args.command == "reconstruct":
        from .run import reconstruct
        phases = "all" if args.phases == "all" else [int(x) for x in args.phases.split(",")]
        print(reconstruct(args.case, args.methods.split(","), phases, args.protocol,
                          args.config, args.out, alphas=args.alphas, monitor=not args.no_device_monitor))
    elif args.command == "evaluate":
        from .evaluate import evaluate_case
        print(evaluate_case(args.case, args.run, args.out, args.roi,
                            alpha_run=args.alpha_run, holdout_run=args.holdout_run,
                            verify=args.verify_reference))
    elif args.command == "workflow":
        from .workflow import run_workflow
        print(run_workflow(args.data_root, args.out, args.config_dir))
    elif args.command == "summary":
        from .workflow import write_summary
        print(write_summary(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
