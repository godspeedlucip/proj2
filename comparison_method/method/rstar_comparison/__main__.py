"""Train, predict and evaluate STAM/MBST from an existing prepared RSTAR dataset."""
import argparse
import math
from pathlib import Path

from rstar4d.config import load_config
from rstar4d.data.contracts import read_manifest, validate_split
from rstar4d.utils.io import atomic_json, read_jsonl, sha256
from rstar4d.evaluation.report import evaluate_predictions

from .predict import predict
from .train import split_rows, train


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def data_flags(parser):
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true", help="enable CUDA bfloat16 autocast")
    parser.add_argument("--tile", type=positive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="command", required=True)
    fit = choices.add_parser("train")
    data_flags(fit)
    fit.add_argument("--method", choices=("stam", "mbst"), required=True)
    fit.add_argument("--sam-checkpoint")
    fit.add_argument("--run-dir", required=True)
    fit.add_argument("--steps", type=positive, help="override the paper-derived training budget")
    fit.add_argument("--batch-size", type=positive)
    fit.add_argument("--val-draws", type=positive, default=4)
    fit.add_argument("--validate-every", type=positive, default=500)
    fit.add_argument("--seed", type=positive, default=2026)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--resume", action="store_true")

    infer = choices.add_parser("predict")
    data_flags(infer)
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--split-name", choices=("test", "val", "train"), default="test")
    infer.add_argument("--overlap", type=int)
    infer.add_argument("--phase-batch", type=positive, default=1, help="MBST inference batch over phases")
    infer.add_argument("--out", required=True)

    score = choices.add_parser("evaluate")
    score.add_argument("--manifest", required=True)
    score.add_argument("--split", required=True)
    score.add_argument("--split-name", choices=("test", "val", "train"), default="test")
    score.add_argument("--predictions", required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--config", help="RSTAR metrics configuration")
    score.add_argument("--projection", action="store_true")

    args = parser.parse_args()
    if args.command == "train":
        if not math.isfinite(args.lr) or args.lr <= 0:
            fit.error("--lr must be finite and positive")
        train(args)
    elif args.command == "predict":
        predict(args)
    else:
        metrics = load_config(args.config, "metrics")
        if args.projection:
            metrics["projection"] = True
        out = Path(args.out).resolve()
        try:
            out.mkdir(parents=True)
        except FileExistsError:
            score.error(f"Evaluation output already exists: {out}")
        source_rows = read_manifest(args.manifest)
        split = validate_split(source_rows, args.split)
        expected = sorted(row["case_id"] for row in split_rows(source_rows, split, args.split_name))
        predictions = Path(args.predictions)
        pred_manifest = predictions / "manifest.jsonl" if predictions.is_dir() else predictions
        actual = sorted(row["case_id"] for row in read_jsonl(pred_manifest))
        if actual != expected:
            score.error(f"Predictions must cover exactly the {args.split_name} split")
        summary = evaluate_predictions(pred_manifest, args.manifest, metrics, out)
        atomic_json(out / "split.json", {
            "name": args.split_name, "case_ids": expected,
            "animal_ids": split[args.split_name], "split_sha256": sha256(args.split),
        })
        print(f"Evaluated {summary['cases']} case(s)")


if __name__ == "__main__":
    main()

