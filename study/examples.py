"""Export deterministic successful test proofs with enough context to replay them."""

import argparse
import json
from pathlib import Path
import subprocess
import textwrap

from geometry_ppo.data import read_rows
from geometry_ppo.lean import BANNED, Verifier
from study.run import METHODS


def export(runs, out):
    out.mkdir(exist_ok=True, parents=True)
    data = {
        s["id"]: s for s in read_rows("data/composition.jsonl") if s["split"] == "test"
    }
    metadata = []
    v = Verifier()
    for arm in ("base",) + METHODS:
        folder = runs / ("sft-41" if arm == "base" else arm + "-41")
        attempts = (
            folder / ("base-test" if arm == "base" else "test") / "attempts.jsonl"
        )
        rows = read_rows(attempts)
        # One short accepted example from each strategy, preferring different families.
        valid = [
            r
            for r in rows
            if r["status"] == "proved"
            and not BANNED.search(r["proof"])
            and "--" not in r["proof"]
        ]
        if not valid:
            continue
        seen = {r["suite"] for r in metadata}
        s = min(
            valid,
            key=lambda r: (
                data[r["id"]]["suite"] in seen,
                len(r["proof"]),
                r["id"],
                r["sample"],
            ),
        )
        row = data[s["id"]]
        if not v.check(
            {"context": row["preamble"], "statement": row["statement"]}, s["proof"]
        ).reward:
            raise ValueError(f"Local verification failed for {arm}")
        meta = dict(
            method=arm,
            seed=41,
            suite=row["suite"],
            id=s["id"],
            sample=s["sample"],
            batch_seed=s["batch_seed"],
        )
        content = (
            row["preamble"]
            + "\n-- "
            + arm.upper()
            + " · "
            + s["id"]
            + " · seed 41 · draw "
            + str(s["sample"] + 1)
            + "\ntheorem candidate "
            + row["statement"]
            + " := by\n"
            + textwrap.indent(s["proof"], "  ")
            + "\n\n#print axioms candidate\n"
        )
        p = out / (arm + ".lean")
        p.write_text(content)
        subprocess.run(["lean", str(p)], check=True)
        metadata.append(meta)
    (out / "index.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs/study"))
    parser.add_argument("--out", type=Path, default=Path("examples"))
    args = parser.parse_args()
    export(args.runs, args.out)
