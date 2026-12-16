from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch

from geometry_ppo.policy import Config, Policy
from geometry_ppo.lean import Verdict
from study.generate import generate
from study.methods import (
    Sample,
    relative_advantages,
    score,
    train_batch,
    grpo_loss,
    sample_group,
    supervised,
)


def test_composition_split():
    rows = list(generate())
    assert len({r["statement"] for r in rows}) == 672
    for split, sizes, count in [
        ("train", {2, 3, 4}, 512),
        ("validation", {5}, 32),
        ("test", {6}, 128),
    ]:
        members = [r for r in rows if r["split"] == split]
        assert {r["operations"] for r in members} == sizes
        assert len(members) == count
        assert len({r["suite"] for r in members}) == 8


def test_grpo_normalization_and_kl():
    x = relative_advantages(torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), 4)
    torch.testing.assert_close(
        x[:4], torch.tensor([-1.0, -1.0, 1.0, 1.0]), atol=3e-4, rtol=0.0
    )
    assert x[4:].abs().sum() == 0
    ep = SimpleNamespace(
        old=torch.zeros(2), advantages=torch.zeros(2), log_ratio=torch.zeros(2)
    )
    assert grpo_loss(torch.zeros(2), ep, 0.2, 0.1) == 0
    assert grpo_loss(torch.ones(2), ep, 0.2, 0.1) > 0


@pytest.fixture
def policy():
    torch.set_num_threads(1)
    return Policy(
        replace(Config.load("configs/smoke.json"), max_new=16), torch.device("cpu")
    )


def test_padded_logprobs_match_unpadded(policy):
    data = [
        Sample(torch.tensor([2, 4, 3]), torch.tensor([4, 3, 1]), {}),
        Sample(torch.tensor([5, 2]), torch.tensor([1]), {}),
    ]
    policy.model.eval()
    lp, v = score(policy, data, 1.0, True)
    expected = [
        policy.score(torch.cat([s.prompt, s.response])[None], len(s.prompt))
        for s in data
    ]
    torch.testing.assert_close(lp, torch.cat([x[0] for x in expected]))
    torch.testing.assert_close(v, torch.cat([x[1] for x in expected]))


@pytest.mark.parametrize("method", ["sft", "ppo", "grpo"])
def test_all_arms_update(policy, method):
    rows = [
        dict(id=str(n), context="import Std", statement=": True" + " " * n)
        for n in range(2)
    ]
    verifier = SimpleNamespace(check=lambda row, proof: Verdict("invalid"))
    samples = sample_group(policy, rows, 4, 41, verifier, 2)
    assert [s.record["id"] for s in samples] == ["0"] * 4 + ["1"] * 4
    for i, s in enumerate(samples):
        s.record["status"] = "proved" if i % 2 else "invalid"
    if method == "sft":
        samples = supervised(policy, rows, {"0": "rfl", "1": "trivial"})
    opt = torch.optim.AdamW(policy.params, lr=0.002, weight_decay=0)
    result = train_batch(policy, opt, samples, method, 4, 2)
    assert result["grad_norm"] > 0
    assert any(
        p.abs().max().item() > 0
        for name, p in policy.model.named_parameters()
        if "lora_B" in name
    )
    assert bool(torch.count_nonzero(policy.value.weight)) == (method == "ppo")
