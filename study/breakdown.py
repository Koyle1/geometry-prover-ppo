"""Audit published scores and break them down using the Python standard library."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (41, 137, 313)
ARMS = ("base", "sft", "ppo", "grpo")
LIMITS = {"test": 160, "validation": 160, "extended": 384}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def verify(rows, ids, seed, limit):
    expected = [
        (name, sample, seed + 100000 + (i // 8) * 8, (i % 8) * 4 + sample)
        for i, name in enumerate(ids)
        for sample in range(4)
    ]
    actual = [
        (r["id"], int(r["sample"]), int(r["batch_seed"]), int(r["position"]))
        for r in rows
    ]
    require(expected == actual, "Unpaired or missing draws")
    require(all(0 < int(r["tokens"]) <= limit for r in rows), "Bad response length")
    won = [r for r in rows if r["status"] == "proved"]
    return dict(
        theorems=len(ids),
        attempts=len(rows),
        accepted=len(won),
        solved=len({r["id"] for r in won}),
        at_limit=sum(int(r["tokens"]) == limit for r in rows),
        timeouts=sum(r["status"] == "timeout" for r in rows),
        rejected=sum(r["status"] == "rejected" for r in rows),
    )


def main(root=ROOT):
    data = root / "results"
    corpus = [
        json.loads(line)
        for line in (root / "data/composition.jsonl").read_text().splitlines()
    ]
    targets = {r["id"]: r for r in corpus}
    known = {r["proof"] for r in corpus if r["split"] == "train"}
    test = [r for r in corpus if r["split"] == "test"]
    strata = {"all": {r["id"] for r in test}}
    for r in test:
        for label in (
            r["suite"],
            "shared_script" if r["proof"] in known else "new_script",
        ):
            strata.setdefault(label, set()).add(r["id"])
    by_run = defaultdict(list)
    for r in read(data / "attempts.csv"):
        require(r["suite"] == targets[r["id"]]["suite"], "Family mismatch")
        by_run[r["split"], r["method"], int(r["seed"])].append(r)
    scores = read(data / "scores.csv")
    summary = json.loads((data / "summary.json").read_text())
    require(
        set(summary) in ({"test", "validation"}, set(LIMITS)), "Missing primary results"
    )
    keys = {(split, arm, seed) for split in summary for arm in ARMS for seed in SEEDS}
    require(keys == set(by_run) and len(scores) == len(keys), "Incomplete study")
    for score in scores:
        split, arm, seed = score["split"], score["method"], int(score["seed"])
        key = (split, arm, seed)
        keys.remove(key)
        subset = "test" if split == "extended" else split
        ids = [r["id"] for r in corpus if r["split"] == subset]
        actual = verify(by_run[key], ids, seed, LIMITS[split])
        require(
            all(int(score[k]) == v for k, v in actual.items()),
            f"Count mismatch for {key}",
        )
        for metric, v in [
            ("pass1", actual["accepted"] / actual["attempts"]),
            ("pass4", actual["solved"] / len(ids)),
        ]:
            stats = summary[split][arm][metric]
            require(
                float(score[metric]) == v == stats["by_seed"][SEEDS.index(seed)],
                f"Score mismatch for {key}",
            )
            require(
                mean(stats["by_seed"]) == stats["mean"]
                and stdev(stats["by_seed"]) == stats["sd"],
                "Summary mismatch",
            )
    control = read(data / "frequency.csv")
    require(
        [(r["id"], int(r["rank"])) for r in control]
        == [(r["id"], i) for r in test for i in range(1, 5)],
        "Incomplete frequency control",
    )
    output = []
    for label, ids in strata.items():
        for split in ("test", "extended"):
            if split not in summary:
                continue
            for arm in ARMS:
                attempts = [
                    r
                    for seed in SEEDS
                    for r in by_run[split, arm, seed]
                    if r["id"] in ids
                ]
                solved = {
                    (r["id"], r["seed"]) for r in attempts if r["status"] == "proved"
                }
                output.append(
                    dict(
                        subset=label,
                        theorems=len(ids),
                        method=arm,
                        budget=LIMITS[split],
                        pass1=mean(r["status"] == "proved" for r in attempts),
                        pass4=len(solved) / (len(ids) * len(SEEDS)),
                        at_limit=mean(
                            int(r["tokens"]) == LIMITS[split] for r in attempts
                        ),
                        mean_tokens=mean(int(r["tokens"]) for r in attempts),
                    )
                )
        hits = [r for r in control if r["id"] in ids and r["status"] == "proved"]
        output.append(
            dict(
                subset=label,
                theorems=len(ids),
                method="frequency",
                budget="",
                pass1=sum(r["rank"] == "1" for r in hits) / len(ids),
                pass4=len({r["id"] for r in hits}) / len(ids),
                at_limit="",
                mean_tokens="",
            )
        )
    with (data / "breakdown.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    print(
        f"Verified {len(scores)} score rows from {sum(map(len, by_run.values()))} evaluation attempts."
    )


if __name__ == "__main__":
    main()
