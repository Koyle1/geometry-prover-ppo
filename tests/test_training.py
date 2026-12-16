from dataclasses import replace
from types import SimpleNamespace
import json
from pathlib import Path
import pytest
import torch
from safetensors.torch import load_file

from geometry_ppo.data import prepare, read_rows
from geometry_ppo.lean import Verifier
from geometry_ppo.experiment import train, evaluate, compare, summarize
from geometry_ppo.policy import Config, Policy
from geometry_ppo.ppo import gae, loss_terms
from geometry_ppo.runtime import World

CFG = Config.load("configs/smoke.json")


def test_gae_terminal():
    r, v = torch.tensor([0., 0., 1.]), torch.tensor([0.3, 0.1, 0.7])
    a, returns = gae(r, v, 1.)
    torch.testing.assert_close(returns, torch.ones_like(r))
    torch.testing.assert_close(a, 1 - v)
    a, _ = gae(r, v, 0.)
    torch.testing.assert_close(a, torch.tensor([-0.2, 0.6, 0.3]))


def test_clips_both_signs():
    ep = SimpleNamespace(advantages=torch.tensor([1., -1.]), old=torch.zeros(2),
                         values=torch.zeros(2), returns=torch.ones(2))
    pg, vf, clipped = loss_terms(torch.tensor([2., .4]).log(), torch.ones(2), ep, .2)
    torch.testing.assert_close(pg, torch.tensor([-1.2, .8]))
    torch.testing.assert_close(vf, torch.full((2,), .32))
    assert clipped.all()


def test_logp_alignment_and_reference():
    world = World(True)
    p = Policy(replace(CFG, temperature=.7), world.device)
    p.model.eval()
    seq = torch.tensor([[2, 3, 4, 5, 6, 1]])
    logits = p.model(input_ids=seq).logits[0, 2:-1].float()
    expected = (logits / .7).log_softmax(-1).gather(-1, seq[0, 3:, None]).flatten()
    lp, value = p.score(seq, 3)
    torch.testing.assert_close(lp, expected)
    assert value.shape == (3,)
    with torch.no_grad():
        for name, param in p.model.named_parameters():
            if "lora_B" in name:
                param.add_(.1)
    assert not torch.allclose(lp, p.score(seq, 3)[0])
    with p.model.disable_adapter():
        torch.testing.assert_close(lp, p.score(seq, 3)[0])


def test_metrics():
    attempts = [dict(id="a", sample=0, status="invalid"), dict(id="a", sample=1, status="proved"),
                dict(id="b", sample=0, status="timeout"), dict(id="b", sample=1, status="invalid")]
    report = summarize(attempts, 2)
    assert report["pass_at_1"] == .25 and report["pass_at_k"] == .5
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(attempts[:-1], 2)


def test_end_to_end_and_resume(tmp_path):
    world = World(True)
    src, data = tmp_path / "raw.jsonl", tmp_path / "prepared"
    rows = [dict(id=str(n), split=split, preamble="import Std",
                 statement=f": ({n} : Nat) = {n}", proof="rfl")
            for n, split in enumerate(("train", "validation", "test"))]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    prepare(src, data, Verifier(), 2)
    args = SimpleNamespace(command="train", out=tmp_path / "train", data=data,
                           lean_project=None, timeout=20, resume=None)
    train(args, CFG, world)
    first, last = args.out / "step-000001", args.out / "step-000002"
    assert read_rows(args.out / "train.jsonl")[0]["reward"] > 0
    assert any("lora_B" in k and torch.count_nonzero(v)
               for k, v in load_file(str(last / "adapter_model.safetensors")).items())
    args.resume, args.out = first, tmp_path / "resumed"
    train(args, CFG, world)
    for name in ("adapter_model.safetensors", "critic.safetensors"):
        original = load_file(str(last / name))
        resumed = load_file(str(args.out / last.name / name))
        for key in original:
            torch.testing.assert_close(original[key], resumed[key], rtol=0, atol=0)
    args.command, args.split, args.k = "eval", "test", 2
    for name, adapter in (("base", None), ("tuned", last)):
        args.adapter, args.out = adapter, tmp_path / name
        evaluate(args, CFG, world)
    assert compare(tmp_path / "base", tmp_path / "tuned")["theorems"] == 1
    path = tmp_path / "tuned" / "summary.json"
    summary = json.loads(path.read_text())
    summary["k"] = 3
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Incompatible"):
        compare(tmp_path / "base", tmp_path / "tuned")
