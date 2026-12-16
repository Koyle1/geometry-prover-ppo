"""One-GPU, batched post-training. All methods share the same response mask."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from geometry_ppo.lean import extract
from geometry_ppo.ppo import Episode, gae, loss_terms


@dataclass
class Sample:
    prompt: torch.Tensor
    response: torch.Tensor
    record: dict


def supervised(policy, rows, gold):
    samples = []
    for row in rows:
        text = "```lean4\n" + gold[row["id"]] + "\n```"
        ids = policy.tok.encode(text, add_special_tokens=False) + [
            policy.tok.eos_token_id
        ]
        if len(ids) > policy.cfg.max_new:
            raise ValueError(f"Reference longer than answer budget for {row['id']}")
        samples.append(
            Sample(
                policy.encode(row)[0],
                torch.tensor(ids, device=policy.device),
                dict(id=row["id"], tokens=len(ids)),
            )
        )
    return samples


@torch.no_grad()
def sample_group(policy, rows, k, seed, verifier, workers):
    """One deterministic batch seed. Adjacent rows are k draws for one prompt."""
    policy.model.eval()
    torch.manual_seed(seed)
    prompts = [policy.encode(row)[0] for row in rows]
    eos = policy.tok.eos_token_id
    inputs = pad_sequence(
        prompts, batch_first=True, padding_value=eos, padding_side="left"
    )
    lengths = torch.tensor([len(p) for p in prompts], device=policy.device)
    mask = (
        torch.arange(inputs.shape[1], device=policy.device)[None, :]
        >= inputs.shape[1] - lengths[:, None]
    )
    output = policy.model.generate(
        input_ids=inputs,
        attention_mask=mask.long(),
        generation_config=policy.generation,
        num_return_sequences=k,
        use_model_defaults=False,
    )
    responses = output[:, inputs.shape[1] :]
    tokens = responses.tolist()
    samples = []
    for i, ids in enumerate(tokens):
        j = i // k
        n = ids.index(eos) + 1 if eos in ids else len(ids)
        text = policy.tok.decode(ids[:n], skip_special_tokens=True)
        proof = extract(text, rows[j]["statement"])
        record = dict(
            id=rows[j]["id"],
            sample=i % k,
            batch_seed=seed,
            position=i,
            proof=proof,
            tokens=n,
        )
        samples.append(Sample(prompts[j], responses[i, :n].clone(), record))

    def check(i):
        return verifier.check(rows[i // k], samples[i].record["proof"]).status

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sample, status in zip(samples, pool.map(check, range(len(samples)))):
            sample.record["status"] = status
    return samples


def score(policy, samples, temperature, critic):
    """Right-pad individually unpadded sequences. Only score the response actions."""
    inputs = pad_sequence(
        [torch.cat([s.prompt, s.response])[:-1] for s in samples],
        batch_first=True,
        padding_value=policy.tok.eos_token_id,
    )
    lengths = torch.tensor(
        [len(s.prompt) + len(s.response) - 1 for s in samples], device=policy.device
    )
    mask = (
        torch.arange(inputs.shape[1], device=policy.device)[None, :] < lengths[:, None]
    )
    base = policy.model.get_base_model()
    states = base.model(
        input_ids=inputs, attention_mask=mask.long(), use_cache=False
    ).last_hidden_state
    hs = torch.cat(
        [
            h[len(s.prompt) - 1 : len(s.prompt) - 1 + len(s.response)]
            for h, s in zip(states, samples)
        ]
    )
    actions = torch.cat([s.response for s in samples])

    def chosen(x, y):
        logits = base.lm_head(x).float() / temperature
        return -torch.nn.functional.cross_entropy(logits, y, reduction="none")

    parts = []
    for x, y in zip(hs.split(256), actions.split(256)):
        parts.append(
            checkpoint(chosen, x, y, use_reentrant=False)
            if torch.is_grad_enabled()
            else chosen(x, y)
        )
    values = policy.value(hs.float()).squeeze(-1) if critic else None
    return torch.cat(parts), values


def relative_advantages(rewards, k):
    if k < 2 or rewards.numel() % k:
        raise ValueError("GRPO requires complete groups of at least two responses")
    r = rewards.reshape(-1, k)
    return (
        (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True, unbiased=False) + 1e-4)
    ).flatten()


@torch.no_grad()
def targets(policy, samples, method, k, micro):
    policy.model.eval()
    c = policy.cfg
    rewards = torch.tensor(
        [float(s.record["status"] == "proved") for s in samples], device=policy.device
    )
    relative = relative_advantages(rewards, k) if method == "grpo" else None
    episodes = []
    for i in range(0, len(samples), micro):
        part = samples[i : i + micro]
        old, v = score(policy, part, c.temperature, method == "ppo")
        with policy.model.disable_adapter():
            ref, _ = score(policy, part, c.temperature, False)
        start = 0
        for j, s in enumerate(part):
            end = start + len(s.response)
            log_ratio = old[start:end] - ref[start:end]
            if method == "ppo":
                shaped = -c.kl * log_ratio
                shaped[-1] += rewards[i + j]
                values = v[start:end]
                adv, ret = gae(shaped, values, c.gae_lambda)
            else:
                values = ret = None
                adv = relative[i + j].expand_as(log_ratio)
            episodes.append(
                Episode(
                    None,
                    len(s.prompt),
                    old[start:end],
                    values,
                    adv,
                    ret,
                    s.record["status"] == "proved",
                    log_ratio,
                )
            )
            start = end
    if method == "ppo":
        all_adv = torch.cat([e.advantages for e in episodes])
        std = all_adv.std(unbiased=False)
        if std.item() > 1e-6:
            for e in episodes:
                e.advantages = (e.advantages - all_adv.mean()) / std
    return episodes


def grpo_loss(logp, ep, clip, kl):
    ratio = (logp - ep.old).exp()
    pg = -torch.minimum(
        ratio * ep.advantages, ratio.clamp(1 - clip, 1 + clip) * ep.advantages
    )
    ref_minus_current = ep.old - ep.log_ratio - logp
    penalty = ref_minus_current.exp() - ref_minus_current - 1
    return (pg + kl * penalty).mean()


def train_batch(policy, optimizer, samples, method, k, micro=4):
    c = policy.cfg
    episodes = targets(policy, samples, method, k, micro) if method != "sft" else None
    policy.model.train()
    params = policy.params if method == "ppo" else policy.actor_params
    total = sum(len(s.response) for s in samples)
    losses = []
    for _ in range(c.epochs):
        optimizer.zero_grad(set_to_none=True)
        reported = torch.zeros((), device=policy.device)
        for i in range(0, len(samples), micro):
            part = samples[i : i + micro]
            logp, values = score(
                policy, part, 1.0 if method == "sft" else c.temperature, method == "ppo"
            )
            if method == "sft":
                loss = -logp.sum() / total
            else:
                terms = []
                offset = 0
                for ep in episodes[i : i + len(part)]:
                    sl = slice(offset, offset + len(ep.old))
                    if method == "ppo":
                        pg, vf, _ = loss_terms(logp[sl], values[sl], ep, c.clip)
                        terms.append((pg.sum() + c.value_weight * vf.sum()) / total)
                    else:
                        terms.append(
                            grpo_loss(logp[sl], ep, c.clip, c.kl) / len(samples)
                        )
                    offset += len(ep.old)
                loss = torch.stack(terms).sum()
            loss.backward()
            reported += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(
            params, c.max_grad_norm, error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(reported.item())
    record = dict(
        tokens=total, loss=losses[-1], first_loss=losses[0], grad_norm=norm.item()
    )
    if episodes:
        record["reward"] = sum(e.reward for e in episodes) / len(episodes)
        record["sampled_kl"] = torch.cat([e.log_ratio for e in episodes]).mean().item()
    return record
