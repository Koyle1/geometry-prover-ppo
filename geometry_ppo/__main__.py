import argparse
import json
from pathlib import Path
from .data import prepare
from .lean import Verifier


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(description="Lean-verified differential geometry PPO")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="check reference proofs and strip solutions")
    prep.add_argument("--source", type=Path, default=Path("data/geometry.jsonl"))
    prep.add_argument("--workers", type=positive, default=2)
    train = sub.add_parser("train")
    train.add_argument("--resume", type=Path)
    evaluate = sub.add_parser("eval")
    evaluate.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument("--k", type=positive, default=4)
    for p in (prep, train, evaluate):
        p.add_argument("--data", type=Path, default=Path("prepared"))
        p.add_argument("--lean-project", type=Path, help="trusted Lake project for extra imports")
        p.add_argument("--timeout", type=positive, default=20)
    for p in (train, evaluate):
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True, help="new directory")
    compare = sub.add_parser("compare")
    compare.add_argument("base", type=Path)
    compare.add_argument("tuned", type=Path)
    compare.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.source, args.data, Verifier(args.lean_project, args.timeout),
                                 args.workers), indent=2))
    elif args.command == "compare":
        from .experiment import compare, write_json
        report = compare(args.base, args.tuned)
        if args.out:
            write_json(args.out, report)
        print(json.dumps(report, indent=2))
    else:
        from .policy import Config
        from .runtime import World
        from .experiment import train, evaluate
        cfg = Config.load(args.config)
        world = World(cfg.model == "tiny")
        try:
            (train if args.command == "train" else evaluate)(args, cfg, world)
        finally:
            world.close()


if __name__ == "__main__":
    main()
