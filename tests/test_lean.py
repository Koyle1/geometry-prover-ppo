import json
from pathlib import Path
import pytest
from geometry_ppo.lean import Verifier, extract, prompt
from geometry_ppo.data import prepare, load_split

ROW = dict(context="import Std", statement="(p : Prop) (h : p) : p", id="p")


@pytest.fixture(scope="module")
def lean():
    return Verifier()


def test_reference_dataset(tmp_path, lean):
    meta = prepare("data/geometry.jsonl", tmp_path, lean, 3)
    assert meta["counts"] == {"train": 11, "validation": 3, "test": 5}
    sets = []
    for split in meta["counts"]:
        rows, _ = load_split(tmp_path, split, lean)
        assert all(set(r) == {"id", "context", "statement"} for r in rows)
        sets.append({r["id"] for r in rows})
    assert len(set.union(*sets)) == 19
    (tmp_path / "train.jsonl").write_text("")
    with pytest.raises(ValueError, match="changed"):
        load_split(tmp_path, "train", lean)


def test_verification(lean):
    assert lean.check(ROW, "exact h").reward == 1
    assert lean.check(ROW, "exact True.intro").status == "invalid"
    classical = dict(ROW, statement="(p : Prop) : p ∨ ¬p")
    assert lean.check(classical, "exact Classical.em p").reward == 1
    tainted = dict(ROW, context="import Std\naxiom cheat : False", statement=": False")
    assert lean.check(tainted, "exact cheat").status == "untrusted"


@pytest.mark.parametrize("body", ["", "sorry", "exact sorryAx _ true", "admit",
                                  "native_decide", "run_tac pure ()", "exact h\n#eval 1",
                                  "exact h\naxiom bad : False", "exact h\n/-"])
def test_disallowed(lean, body):
    assert lean.check(ROW, body).status == "rejected"


def test_extraction():
    text = "Plan\n```lean4\nimport Std\ntheorem candidate (p : Prop) (h : p) : p := by\n  exact h\n```"
    assert extract(text, ROW["statement"]) == "exact h"
    assert extract("by\n  intro x\n  exact x", ": True") == "intro x\nexact x"
    assert "secret" not in prompt(dict(ROW, proof="secret"))


def test_repeated_statement(tmp_path, lean):
    src = tmp_path / "raw.jsonl"
    row = dict(id="a", split="train", preamble="import Std", statement=": True", proof="trivial")
    src.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, id="b", split="test")))
    with pytest.raises(ValueError, match="repeated"):
        prepare(src, tmp_path, lean, 1)


def test_timeout(lean):
    verify = Verifier(timeout=0.00001)
    assert verify.check(ROW, "exact h").status == "timeout"


def test_line_comments_are_removed_before_filtering(lean):
    assert lean.check(ROW, "-- Use `exact` here\nexact h -- no sorry needed").reward == 1
    assert lean.check(ROW, "-- exact h").status == "rejected"
    assert lean.check(ROW, "-- `exact`\nsorry -- incomplete").status == "rejected"
    assert lean.check(ROW, "exact h -- accepted\n#eval 1").status == "rejected"
