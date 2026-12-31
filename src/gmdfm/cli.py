"""Command-line interface for local prediction, training and verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from . import __version__
from .kernel import BUNDLES, CHECKPOINTS, GMDFM, POLICIES


def _parser():
    parser = argparse.ArgumentParser(prog="gmdfm", description=__doc__)
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("predict", help="Forecast one or more JSON requests")
    run.add_argument(
        "files", nargs="*", type=Path, help="Request files in order. Use - or omit for stdin."
    )
    group = run.add_mutually_exclusive_group()
    group.add_argument(
        "--policy", choices=BUNDLES, default="direct", help="Bundled checkpoint (default direct)"
    )
    group.add_argument(
        "--checkpoint", type=Path, help="Custom directory with weights.npz and model.json"
    )
    run.add_argument("--operator", type=Path, help="Matching custom field operator directory")
    run.add_argument("--output", type=Path, help="Write to a new file instead of stdout")
    verify = sub.add_parser(
        "verify", help="Check bundled parameters, extensions and a test forecast"
    )
    verify.add_argument("--policy", choices=BUNDLES, help="Only verify this bundle")
    fit = sub.add_parser("train", help="Train a new temporal model")
    group = fit.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--synthetic", action="store_true", help="Generate small training examples locally"
    )
    group.add_argument(
        "--data", type=Path, help="JSON Lines file with one independent history per line"
    )
    group.add_argument("--cache", type=Path, help="Directory with manifest.json and split arrays")
    fit.add_argument("--output", type=Path, required=True, help="New checkpoint directory")
    fit.add_argument("--policy", choices=POLICIES, default="direct")
    fit.add_argument(
        "--steps", type=int, default=4000, help="Number of optimizer steps (minimum 20)"
    )
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--burn", type=int, help="Initial steps at fixed auxiliary weight")
    fit.add_argument(
        "--every", type=int, default=25, help="Update the adaptive policy every N steps"
    )
    fit.add_argument("--domains", help="Select a subset of LNEP, preserving order")
    fit.add_argument(
        "--monitor", action="store_true", help="Log validation losses from a separate cache split"
    )
    prepare = sub.add_parser("prepare", help="Process local copies of the original source archives")
    prepare.add_argument("--raw", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True, help="New cache directory")
    op = sub.add_parser("train-operator", help="Fit a spatial operator to a frozen checkpoint")
    op.add_argument("--checkpoint", required=True, type=Path)
    op.add_argument("--output", required=True, type=Path)
    op.add_argument("--seed", type=int, default=137)
    for p in (run, verify, fit, op):
        p.add_argument("--device", default="cpu", help="PyTorch device (default cpu)")
        p.add_argument("--threads", type=int, default=2, help="CPU threads (default 2)")
    return parser


def _read(path):
    return (
        json.load(sys.stdin) if str(path) == "-" else json.loads(path.read_text(encoding="utf-8"))
    )


def _records(path):
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {n}") from exc


def check_bundle(policy, device):
    model = GMDFM(policy, device=device)
    pred = model.predict({"kind": "text", "text": "The tide turned at "})
    if abs(sum(pred["probabilities"]) - 1) > 1e-5:
        raise ValueError("Invalid output distribution")
    ids = {"policy": policy, "weight_id": model.verify()}
    if policy != "consensus":
        ids["operator_id"] = model._spatial().meta["sha256"]
    if policy == "reference":
        from .hourly import read_adapter

        core = model._predictor.model
        _, meta = read_adapter(CHECKPOINTS / policy, core, core)
        ids["adapter_id"] = meta["adapter_sha256"]
    return ids


def _run(args):
    if hasattr(args, "threads"):
        if args.threads < 1:
            raise ValueError("Use a positive thread count")
        torch.set_num_threads(args.threads)
    if args.command == "verify":
        bundles = (args.policy,) if args.policy else BUNDLES
        print(json.dumps([check_bundle(p, args.device) for p in bundles], indent=2))
    elif args.command == "predict":
        if args.operator and not args.checkpoint:
            raise ValueError("--operator requires --checkpoint")
        if args.files.count(Path("-")) > 1:
            raise ValueError("Standard input can only be read once")
        model = (
            GMDFM.from_checkpoint(args.checkpoint, operator=args.operator, device=args.device)
            if args.checkpoint
            else GMDFM(args.policy, device=args.device)
        )
        results = model.many(_read(p) for p in args.files or [Path("-")])
        text = json.dumps(
            results[0] if len(results) == 1 else results,
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
        )
        if args.output:
            with args.output.open("x", encoding="utf-8") as out:
                print(text, file=out)
        else:
            print(text)
    elif args.command == "prepare":
        from .data import build

        build(args.raw, args.output)
    elif args.command == "train-operator":
        from .training import train_operator

        train_operator(args.checkpoint, args.output, seed=args.seed, device=args.device)
    elif args.command == "train":
        from .training import synthetic_records, train

        records = (
            synthetic_records(args.seed)
            if args.synthetic
            else _records(args.data)
            if args.data
            else None
        )
        result = train(
            args.output,
            policy=args.policy,
            steps=args.steps,
            seed=args.seed,
            device=args.device,
            cache=args.cache,
            records=records,
            domains=args.domains,
            burn=args.burn,
            every=args.every,
            monitor=args.monitor,
        )
        print("Saved", result["weight_id"], "in", args.output)


def main():
    parser = _parser()
    try:
        _run(parser.parse_args())
    except (OSError, KeyError, ValueError, RuntimeError, ArithmeticError) as exc:
        parser.error(str(exc))
