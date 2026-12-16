"""Token-level PPO. Each complete attempt is one episode."""
from dataclasses import dataclass
import torch


@dataclass
class Episode:
    seq: torch.Tensor
    n: int
    old: torch.Tensor
    values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    reward: float
    log_ratio: torch.Tensor


def gae(rewards, values, decay):
    # Undiscounted finite episode. A truncated answer is scored as submitted.
    next_values = torch.cat((values[1:], values.new_zeros(1)))
    deltas = rewards + next_values - values
    advantages = torch.empty_like(values)
    acc = values.new_zeros(())
    for i in reversed(range(len(values))):
        acc = deltas[i] + decay * acc
        advantages[i] = acc
    return advantages, advantages + values


@torch.no_grad()
def collect(policy, row, verifier):
    seq, n, body = policy.sample(row)
    verdict = verifier.check(row, body)
    old, values = policy.score(seq, n)
    with policy.model.disable_adapter():
        reference, _ = policy.score(seq, n)
    log_ratio = old - reference
    rewards = -policy.cfg.kl * log_ratio
    rewards[-1] += verdict.reward
    advantages, returns = gae(rewards, values, policy.cfg.gae_lambda)
    ep = Episode(seq, n, old, values, advantages, returns, verdict.reward, log_ratio)
    return ep, dict(id=row["id"], proof=body, status=verdict.status, tokens=len(old))


def loss_terms(logp, values, ep, clip):
    ratio = (logp - ep.old).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    actor = -torch.minimum(ratio * ep.advantages, clipped * ep.advantages)
    vclip = ep.values + (values - ep.values).clamp(-clip, clip)
    critic = 0.5 * torch.maximum((values - ep.returns).square(), (vclip - ep.returns).square())
    return actor, critic, (ratio - 1).abs() > clip


def update(policy, optimizer, episodes, world):
    cfg = policy.cfg
    advantages = torch.cat([ep.advantages for ep in episodes])
    ratios = torch.cat([ep.log_ratio for ep in episodes])
    stats = world.sum(torch.stack((
        advantages.new_tensor(len(advantages)), advantages.sum(), advantages.square().sum(),
        ratios.sum(), advantages.new_tensor(sum(ep.reward for ep in episodes)),
    )))
    count, total, squares, kl, successes = stats.tolist()
    mean = total / count
    std = max(0.0, squares / count - mean**2) ** 0.5
    if std > 1e-6:
        for ep in episodes:
            ep.advantages = (ep.advantages - mean) / std

    policy.model.train()
    metrics = torch.zeros(3, device=world.device)
    for _ in range(cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        for ep in episodes:
            logp, values = policy.score(ep.seq, ep.n)
            actor, critic, clipped = loss_terms(logp, values, ep, cfg.clip)
            # Sum once globally, even when ranks generated different token counts.
            loss = (actor.sum() + cfg.value_weight * critic.sum()) / count
            loss.backward()
            metrics += torch.stack((actor.detach().sum(), critic.detach().sum(), clipped.sum()))
        world.sync_gradients(policy.params)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.params, cfg.max_grad_norm, error_if_nonfinite=True
        )
        optimizer.step()
    pg, vf, fraction = (world.sum(metrics) / (count * cfg.epochs)).tolist()
    return dict(tokens=int(count), reward=successes / (len(episodes) * world.size),
                sampled_kl=kl / count, policy_loss=pg, value_loss=vf,
                clip_fraction=fraction, grad_norm=grad_norm.item())
