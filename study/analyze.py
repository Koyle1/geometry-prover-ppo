"""Audit the nine arms and export machine-independent result tables."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import random

from geometry_ppo.data import digest, read_rows
from geometry_ppo.experiment import summarize, write_json
from study.run import BATCH, DRAWS, METHODS, SEEDS

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("base",) + METHODS


def read(path):
    return json.loads(path.read_text())


def check(ok, problem):
    if not ok:
        raise ValueError(problem)


def export(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def expected_draws(ids, seed):
    return [
        (name, sample, seed + 100000 + i // BATCH * BATCH, (i % BATCH) * DRAWS + sample)
        for i, name in enumerate(ids)
        for sample in range(DRAWS)
    ]


def collect(runroot, out, source, extended=False):
    out.mkdir(exist_ok=True, parents=True)
    corpus = read_rows(source)
    source_hash = digest(source.read_bytes())
    suite = {r["id"]: r["suite"] for r in corpus}
    sets = {
        s: [r["id"] for r in corpus if r["split"] == s]
        for s in ("train", "validation", "test")
    }
    check(
        len(suite) == len(corpus) == 672
        and list(map(len, sets.values())) == [512, 32, 128],
        "Unexpected corpus",
    )
    scores, train, items = [], [], []
    shared = None
    for seed in SEEDS:
        order = sets["train"].copy()
        random.Random(seed).shuffle(order)
        for method in METHODS:
            folder = runroot / f"{method}-{seed}"
            info = read(folder / "run.json")
            done = read(folder / "completed.json")
            cfg = info["config"]
            check(done == {"updates": 64, "train_prompts": 512}, "Incomplete arm")
            check(
                info["seed"] == seed == cfg["seed"] and info["method"] == method,
                "Wrong arm",
            )
            check(info["dataset"]["source_sha256"] == source_hash, "Wrong source")
            check(info["resolved_revision"] == cfg["revision"], "Wrong model revision")
            check(
                info["batch_prompts"] == BATCH
                and info["eval_draws"] == DRAWS
                and info["group_size"] == 4,
                "Different batch or draw count",
            )
            comparable = {
                k: v for k, v in info.items() if k not in ("seed", "method", "config")
            }
            comparable["config"] = {k: v for k, v in cfg.items() if k != "seed"}
            if shared is None:
                shared = comparable
            check(shared == comparable, "Unmatched environments")
            draws = 1 if method == "sft" else 4
            rollouts = read_rows(folder / "rollouts.jsonl")
            check(
                [r["id"] for r in rollouts]
                == [name for name in order for _ in range(draws)],
                "Prompt order or coverage mismatch",
            )
            steps = read_rows(folder / "train.jsonl")
            check(len(steps) == 64, "Missing updates")
            for i, m in enumerate(steps, 1):
                batch = rollouts[(i - 1) * BATCH * draws : i * BATCH * draws]
                check(
                    m["step"] == i and all(math.isfinite(x) for x in m.values()),
                    "Invalid metric",
                )
                check(
                    all(s["step"] == i for s in batch)
                    and sum(s["tokens"] for s in batch) == m["tokens"],
                    "Step or token mismatch",
                )
                if draws > 1:
                    check(
                        all(
                            (r["batch_seed"], r["sample"], r["position"])
                            == (seed + 1000 + i, j % draws, j)
                            for j, r in enumerate(batch)
                        ),
                        "Training RNG mismatch",
                    )
                    check(
                        mean(s["status"] == "proved" for s in batch) == m["reward"],
                        "Wrong reward",
                    )
                train.append(
                    dict(
                        method=method,
                        seed=seed,
                        step=i,
                        tokens=m["tokens"],
                        loss=m["loss"],
                        grad_norm=m["grad_norm"],
                        reward=m.get("reward", ""),
                        sampled_kl=m.get("sampled_kl", ""),
                    )
                )
        for arm in ARMS:
            parent = "sft" if arm == "base" else arm
            for split in (
                ("test", "validation", "extended")
                if extended
                else ("test", "validation")
            ):
                if split == "extended":
                    e = read(runroot / f"{parent}-{seed}" / "extended.json")
                    check(
                        e == dict(max_new=384, step=64, seed=seed, method=parent),
                        "Wrong long-budget checkpoint",
                    )
                phase = ("base-" if arm == "base" else "") + split
                path = runroot / f"{parent}-{seed}" / phase
                rows = read_rows(path / "attempts.jsonl")
                expected = expected_draws(
                    sets["test" if split == "extended" else split], seed
                )
                check(
                    [
                        (r["id"], r["sample"], r["batch_seed"], r["position"])
                        for r in rows
                    ]
                    == expected,
                    "Unpaired evaluation",
                )
                report = summarize(rows, DRAWS)
                check(
                    report == read(path / "summary.json"),
                    "Reported and calculated scores differ",
                )
                scores.append(
                    dict(
                        method=arm,
                        seed=seed,
                        split=split,
                        theorems=report["theorems"],
                        attempts=len(rows),
                        accepted=report["statuses"].get("proved", 0),
                        solved=sum(r["solved"] for r in report["by_id"].values()),
                        pass1=report["pass_at_1"],
                        pass4=report["pass_at_k"],
                        at_limit=sum(
                            r["tokens"]
                            == (384 if split == "extended" else cfg["max_new"])
                            for r in rows
                        ),
                        timeouts=report["statuses"].get("timeout", 0),
                        rejected=report["statuses"].get("rejected", 0),
                    )
                )
                for r in rows:
                    items.append(
                        dict(
                            method=arm,
                            seed=seed,
                            split=split,
                            suite=suite[r["id"]],
                            id=r["id"],
                            sample=r["sample"],
                            batch_seed=r["batch_seed"],
                            position=r["position"],
                            tokens=r["tokens"],
                            status=r["status"],
                        )
                    )
    export(out / "scores.csv", scores)
    export(out / "training.csv", train)
    export(out / "attempts.csv", items)
    write_json(out / "protocol.json", shared)
    return aggregate(scores, out)


def aggregate(scores, out):
    summary = {}
    for split in dict.fromkeys(r["split"] for r in scores):
        summary[split] = {}
        for method in ARMS:
            rows = [s for s in scores if s["split"] == split and s["method"] == method]
            check(
                [int(r["seed"]) for r in rows] == list(SEEDS),
                "Each method needs the same three seeds",
            )
            vals = {}
            for metric in ("pass1", "pass4"):
                numbers = [float(r[metric]) for r in rows]
                vals[metric] = dict(
                    mean=mean(numbers), sd=stdev(numbers), by_seed=numbers
                )
            summary[split][method] = vals
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs/study"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--source", type=Path, default=Path("data/composition.jsonl"))
    p.add_argument("--from-csv", action="store_true")
    p.add_argument("--extended", action="store_true")
    a = p.parse_args()
    if a.from_csv:
        with (a.out / "scores.csv").open() as f:
            report = aggregate(list(csv.DictReader(f)), a.out)
    else:
        report = collect(a.runs, a.out, a.source, a.extended)
    print(json.dumps(report, indent=2))
