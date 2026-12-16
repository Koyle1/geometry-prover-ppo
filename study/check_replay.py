"""Cross-check the published replay counts against the evaluation and training tables."""

from collections import Counter
import json
from pathlib import Path

from study.breakdown import read, require


def audit(data):
    attempts = read(data / "attempts.csv")
    batches = read(data / "training.csv")
    rl = [r for r in batches if r["method"] in {"ppo", "grpo"}]
    require(len(rl) == 384, "Missing training batches")
    for phase in ("primary", "extended"):
        records = [
            r for r in attempts if (r["split"] == "extended") == (phase == "extended")
        ]
        checks = [
            json.loads((data / "replay" / f"{phase}-{i}.json").read_text())
            for i in range(8)
        ]
        counts = Counter()
        for i, shard in enumerate(checks):
            require(
                shard["index"] == i
                and shard["phase"] == phase
                and shard["shards"] == 8,
                "Unexpected shard identity",
            )
            require(
                shard["include_training"] == (phase == "primary"),
                "Unexpected training scope",
            )
            require(not shard["mismatches"], "Unresolved replay mismatch")
            require(
                sum(shard["statuses"].values())
                == shard["records"]
                >= shard["distinct"]
                > 0,
                "Bad shard counts",
            )
            counts.update(shard["statuses"])
        expected = Counter(r["status"] for r in records)
        n_train = 32 * len(rl) if phase == "primary" else 0
        successes = sum(32 * float(r["reward"]) for r in rl) if n_train else 0
        require(sum(counts.values()) == len(records) + n_train, "Wrong attempt count")
        require(
            counts["proved"] == expected["proved"] + successes, "Proof count mismatch"
        )
        if not n_train:
            require(counts == expected, "Different evaluation status counts")
        print(
            phase,
            sum(counts.values()),
            "verdicts,",
            sum(s["distinct"] for s in checks),
            "distinct pairs,",
            counts["proved"],
            "accepted attempts",
        )


if __name__ == "__main__":
    audit(Path("results"))
