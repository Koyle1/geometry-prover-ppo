"""Non-neural control using only training proofs and the task's family label."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from pathlib import Path

from geometry_ppo.data import read_rows
from geometry_ppo.lean import Verifier


def candidates(corpus):
    counts = defaultdict(Counter)
    for row in corpus:
        if row["split"] == "train":
            counts[row["suite"]][row["proof"]] += 1
    return {
        suite: sorted(freq, key=lambda p: (-freq[p], p))[:4]
        for suite, freq in counts.items()
    }


def run(corpus, workers, output):
    ranked = candidates(corpus)
    jobs = [
        (row, rank, proof)
        for row in corpus
        if row["split"] == "test"
        for rank, proof in enumerate(ranked[row["suite"]], 1)
    ]
    verifier = Verifier(timeout=60)

    def verify(job):
        row, rank, proof = job
        target = dict(context=row["preamble"], statement=row["statement"])
        status = verifier.check(target, proof).status
        if status == "timeout":
            raise RuntimeError(f"Timeout for {row['id']} at rank {rank}")
        return row["id"], row["suite"], rank, status

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(verify, jobs))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["id", "suite", "rank", "status"])
        writer.writerows(rows)
    for limit in [1, 4]:
        solved = {
            name
            for name, _, rank, status in rows
            if rank <= limit and status == "proved"
        }
        print(limit, "attempt(s):", len(solved), "solved of", len({r[0] for r in rows}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results/frequency.csv"))
    a = p.parse_args()
    run(read_rows("data/composition.jsonl"), a.workers, a.out)
