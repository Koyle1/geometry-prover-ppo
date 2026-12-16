import csv
from pathlib import Path
import shutil

import pytest

from study.breakdown import main, verify
from study.frequency import candidates


def test_frequency_uses_only_training_scripts():
    corpus = [
        dict(split=split, suite="first", proof=proof)
        for split, proof in [
            ("train", "omega"),
            ("train", "simp"),
            ("train", "omega"),
            ("train", "rfl"),
            ("test", "extra"),
            ("validation", "extra"),
            ("test", "extra"),
        ]
    ]
    assert candidates(corpus) == {"first": ["omega", "rfl", "simp"]}


def test_missing_or_unpaired_draws_fail():
    rows = [
        dict(
            id="a",
            sample=i,
            position=i,
            batch_seed=100041,
            tokens=4,
            status="invalid" if i else "proved",
        )
        for i in range(4)
    ]
    assert verify(rows, ["a"], 41, 160)["solved"] == 1
    with pytest.raises(ValueError, match="draws"):
        verify(rows[:-1], ["a"], 41, 160)
    with pytest.raises(ValueError, match="draws"):
        verify(rows, ["a"], 137, 160)


def test_published_results_recompute(tmp_path):
    for directory in ("results", "data"):
        (tmp_path / directory).mkdir()
    for path in [
        "data/composition.jsonl",
        "results/attempts.csv",
        "results/scores.csv",
        "results/summary.json",
        "results/frequency.csv",
    ]:
        shutil.copyfile(path, tmp_path / path)
    main(tmp_path)
    assert (tmp_path / "results/breakdown.csv").read_bytes() == Path(
        "results/breakdown.csv"
    ).read_bytes()
    with Path("results/breakdown.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {
        r["subset"]: int(r["theorems"]) for r in rows if r["subset"].endswith("_script")
    } == {"shared_script": 56, "new_script": 72}


def test_replay_matches_public_scores():
    from study.check_replay import audit

    audit(Path("results"))
