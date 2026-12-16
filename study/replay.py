"""Replay saved attempts in separate Lean processes without loading the model."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter

from geometry_ppo.data import read_rows, digest
from geometry_ppo.lean import Verifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs/study"))
    parser.add_argument("--data", type=Path, default=Path("prepared-study"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--timeout",
        type=int,
        default=20,
        help="Lean wall time per distinct proof, in seconds",
    )
    parser.add_argument("--out", type=Path, default=Path("results/replay.json"))
    parser.add_argument("--training", action="store_true")
    parser.add_argument(
        "--phase", choices=["all", "primary", "extended"], default="all"
    )
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.index < args.shards:
        raise ValueError("Invalid replay shard")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.data / "manifest.json").read_text())
    rows = {}
    for split in ("train", "validation", "test"):
        f = args.data / (split + ".jsonl")
        if digest(f.read_bytes()) != metadata["sha256"][split]:
            raise ValueError(f"Bad split hash for {split}")
        for r in read_rows(f):
            rows[r["id"]] = r
    files = sorted(args.runs.glob("*/*/attempts.jsonl"))
    if args.phase != "all":
        files = [
            f
            for f in files
            if f.parent.name.endswith("extended") == (args.phase == "extended")
        ]
    expected = {"all": 36, "primary": 24, "extended": 12}[args.phase]
    if len(files) != expected:
        raise ValueError(f"Expected {expected} evaluation files. Found {len(files)}")
    if args.training:
        files += sorted(args.runs.glob("ppo-*/rollouts.jsonl")) + sorted(
            args.runs.glob("grpo-*/rollouts.jsonl")
        )
    records = [(str(f.relative_to(args.runs)), r) for f in files for r in read_rows(f)]
    records = [
        (f, r)
        for f, r in records
        if int(digest(json.dumps([r["id"], r["proof"]]).encode())[:8], 16) % args.shards
        == args.index
    ]
    pairs = sorted({(r["id"], r["proof"]) for _, r in records})
    print("Records and distinct pairs", len(records), len(pairs), flush=True)
    if args.timeout <= 0:
        raise ValueError("Expected a positive timeout")
    verifier = Verifier(timeout=args.timeout)

    def verify(pair):
        name, proof = pair
        return verifier.check(rows[name], proof).status

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        verdicts = dict(zip(pairs, executor.map(verify, pairs)))
    errors = [
        dict(
            file=f,
            id=r["id"],
            seed=r["batch_seed"],
            position=r["position"],
            observed=r["status"],
            replay=verdicts[r["id"], r["proof"]],
        )
        for f, r in records
        if r["status"] != verdicts[r["id"], r["proof"]]
    ]
    report = dict(
        phase=args.phase,
        timeout_seconds=args.timeout,
        index=args.index,
        shards=args.shards,
        records=len(records),
        distinct=len(pairs),
        include_training=args.training,
        statuses=dict(Counter(r["status"] for _, r in records)),
        mismatches=errors,
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("Mismatches", len(errors), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
