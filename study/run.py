"""Run one arm of the controlled comparison. One worker owns one GPU."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import random

import torch

from geometry_ppo.data import load_split, read_rows, digest
from geometry_ppo.experiment import append, write_json, summarize, checkpoint
from geometry_ppo.lean import Verifier
from geometry_ppo.policy import Config, Policy
from study.methods import sample_group, supervised, train_batch

SEEDS = (41, 137, 313)
METHODS = ("sft", "ppo", "grpo")
BATCH = 8
DRAWS = 4


def evaluate(policy, verifier, rows, dest, seed, workers):
    dest.mkdir()
    records = []
    for i in range(0, len(rows), BATCH):
        batch = sample_group(
            policy, rows[i : i + BATCH], DRAWS, seed + 100000 + i, verifier, workers
        )
        logs = [s.record for s in batch]
        append(dest / "attempts.jsonl", logs)
        records.extend(logs)
    report = summarize(records, DRAWS)
    write_json(dest / "summary.json", report)
    print(dest, report["pass_at_1"], report["pass_at_k"], flush=True)


def run(args):
    cfg = replace(Config.load(args.config), seed=args.seed)
    if cfg.model == "tiny":
        torch.set_num_threads(1)
    device = torch.device("cpu" if cfg.model == "tiny" else "cuda:0")
    v = Verifier(timeout=20)
    train, manifest = load_split(args.data, "train", v)
    val, _ = load_split(args.data, "validation", v)
    test, _ = load_split(args.data, "test", v)
    if cfg.updates * BATCH != len(train):
        raise ValueError("Schedule must cover each training statement exactly once")
    gold = {}
    if args.method == "sft":
        if digest(args.source.read_bytes()) != manifest["source_sha256"]:
            raise ValueError("SFT source hash does not match the verified corpus")
        gold = {
            r["id"]: r["proof"] for r in read_rows(args.source) if r["split"] == "train"
        }
        assert set(gold) == {r["id"] for r in train}
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    policy = Policy(cfg, device)
    meta = dict(
        config=asdict(cfg),
        method=args.method,
        seed=args.seed,
        group_size=cfg.rollouts_per_rank,
        batch_prompts=BATCH,
        eval_draws=DRAWS,
        lean=v.version,
        dataset=manifest,
        resolved_revision=policy.revision,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
        world_size=1,
        verifier_sha256=digest(Path("geometry_ppo/lean.py").read_bytes()),
    )
    write_json(out / "run.json", meta)
    if args.method == "sft":
        # The unmodified base is evaluated once per seed before any optimisation.
        for split, rows in [("validation", val), ("test", test)]:
            evaluate(policy, v, rows, out / ("base-" + split), args.seed, args.workers)
    random.Random(args.seed).shuffle(train)
    groups = [dict(params=policy.actor_params, lr=cfg.learning_rate)]
    if args.method == "ppo":
        groups.append(
            dict(params=policy.value.parameters(), lr=cfg.value_learning_rate)
        )
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    for step in range(1, cfg.updates + 1):
        batch = train[(step - 1) * BATCH : step * BATCH]
        k = cfg.rollouts_per_rank
        if args.method == "sft":
            samples = supervised(policy, batch, gold)
        else:
            samples = sample_group(
                policy, batch, k, args.seed + 1000 + step, v, args.workers
            )
        metrics = train_batch(
            policy, optimizer, samples, args.method, k, micro=args.micro
        )
        metrics["step"] = step
        append(out / "train.jsonl", [metrics])
        append(out / "rollouts.jsonl", [dict(s.record, step=step) for s in samples])
        print(step, metrics, flush=True)
        if step % cfg.save_every == 0 or step == cfg.updates:
            checkpoint(out, policy, optimizer, meta, step)
    for split, rows in [("validation", val), ("test", test)]:
        evaluate(policy, v, rows, out / split, args.seed, args.workers)
    write_json(
        out / "completed.json", dict(updates=cfg.updates, train_prompts=len(train))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/study.json"))
    p.add_argument("--source", type=Path, default=Path("data/composition.jsonl"))
    p.add_argument("--data", type=Path, default=Path("prepared-study"))
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--micro", type=int, default=4)
    run(p.parse_args())
