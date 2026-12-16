from dataclasses import replace
import torch

from geometry_ppo.policy import Config, Policy
from geometry_ppo.ppo import Episode, gae, update
from geometry_ppo.runtime import World


def test_checkpointed_multitoken_update():
    world = World(True)
    cfg = replace(Config.load("configs/smoke.json"), max_new=100, epochs=1)
    policy = Policy(cfg, world.device)
    policy.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(policy.params, lr=1e-3)
    episodes = []
    for length in (4, 69):
        # Cross the 64-token logit chunk boundary with unequal sequence lengths.
        seq = torch.randint(2, 7, (1, length + 3))
        policy.model.eval()
        with torch.no_grad():
            old, values = policy.score(seq, 3)
            rewards = torch.zeros_like(old)
            rewards[-1] = 1
            adv, ret = gae(rewards, values, .97)
            episodes.append(Episode(seq, 3, old, values, adv, ret, 1., old - old))
    metrics = update(policy, optimizer, episodes, world)
    assert metrics["tokens"] == 73
    assert metrics["grad_norm"] > 0
    assert abs(metrics["policy_loss"]) < 1e-5
    assert metrics["clip_fraction"] == 0
