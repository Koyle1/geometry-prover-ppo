"""Secondary test-only evaluation at 384 generated tokens with frozen weights."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import torch

from geometry_ppo.data import load_split, digest
from geometry_ppo.experiment import write_json
from geometry_ppo.lean import Verifier
from geometry_ppo.policy import Config, Policy
from study.run import SEEDS, METHODS, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs/study"))
    parser.add_argument("--data", type=Path, default=Path("prepared-study"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    root = args.runs / f"{args.method}-{args.seed}"
    old = json.loads((root / "run.json").read_text())
    assert (root / "completed.json").exists()
    cfg = replace(Config.load("configs/study.json"), seed=args.seed)
    verifier = Verifier()
    test, manifest = load_split(args.data, "test", verifier)
    if (
        old["config"] != asdict(cfg)
        or old["dataset"] != manifest
        or old["method"] != args.method
    ):
        raise ValueError("Primary study mismatch")
    if old["verifier_sha256"] != digest(Path("geometry_ppo/lean.py").read_bytes()):
        raise ValueError("Verifier mismatch")
    cfg = replace(cfg, max_new=384)
    policy = Policy(cfg, torch.device("cuda:0"), root / "step-000064", training=False)
    if args.method == "sft":
        with policy.model.disable_adapter():
            evaluate(
                policy, verifier, test, root / "base-extended", args.seed, args.workers
            )
    evaluate(policy, verifier, test, root / "extended", args.seed, args.workers)
    write_json(
        root / "extended.json",
        dict(max_new=384, step=64, seed=args.seed, method=args.method),
    )


if __name__ == "__main__":
    main()
