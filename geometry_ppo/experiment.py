import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import save_file
from .data import load_split, digest
from .lean import Verifier
from .policy import Policy
from .ppo import collect, update


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def append(path, rows):
    with path.open("a") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def checkpoint(root, policy, optimizer, metadata, step):
    path = root / f"step-{step:06d}"
    tmp = root / f".step-{step:06d}.tmp"
    tmp.mkdir()
    policy.model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
    save_file(policy.value.state_dict(), str(tmp / "critic.safetensors"))
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    write_json(tmp / "run.json", {**metadata, "step": step})
    tmp.rename(path)
    print(f"Saved {path}", flush=True)


def validate_checkpoint(path, cfg, dataset, world, resume=False):
    saved = json.loads((path / "run.json").read_text())
    if dataset != saved["dataset"]:
        raise ValueError("Checkpoint dataset or Lean environment mismatch")
    keys = set(asdict(cfg)) - {"updates", "save_every"} if resume else {
        "model", "revision", "lora_rank", "seed"
    }
    if any(saved["config"][key] != getattr(cfg, key) for key in keys):
        raise ValueError("Checkpoint configuration mismatch")
    if resume and saved.get("verifier_sha256") != digest(Path(__file__).with_name("lean.py").read_bytes()):
        raise ValueError("Cannot resume training with a different or unrecorded verifier")
    if resume and saved["world_size"] != world.size:
        raise ValueError("Resume with the original number of workers")
    return saved


def setup(args, cfg, world, split):
    verifier = Verifier(args.lean_project, args.timeout)
    rows, dataset = load_split(args.data, split, verifier)
    training = args.command == "train"
    adapter = args.resume if training else args.adapter
    saved = validate_checkpoint(adapter, cfg, dataset, world, training) if adapter else None
    if world.rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
    world.barrier()
    policy = Policy(cfg, world.device, adapter, training)
    world.broadcast_parameters(policy.params)
    if saved and saved["resolved_revision"] != policy.revision:
        raise ValueError("Base model revision changed")
    metadata = dict(config=asdict(cfg), dataset=dataset, world_size=world.size,
                    verifier_sha256=digest(Path(__file__).with_name("lean.py").read_bytes()),
                    resolved_revision=policy.revision, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name() if world.device.type == "cuda" else "cpu",
                    lean_project=str(args.lean_project or "bundled"), timeout=args.timeout,
                    checkpoint=str(adapter.resolve()) if adapter else None)
    if world.rank == 0:
        write_json(args.out / "run.json", metadata)
    return verifier, rows, policy, metadata, saved


def train(args, cfg, world):
    verifier, rows, policy, meta, saved = setup(args, cfg, world, "train")
    optimizer = torch.optim.AdamW([
        dict(params=policy.actor_params, lr=cfg.learning_rate),
        dict(params=policy.value.parameters(), lr=cfg.value_learning_rate),
    ], weight_decay=0)
    start = 0
    if saved:
        optimizer.load_state_dict(torch.load(args.resume / "optimizer.pt", map_location="cpu",
                                             weights_only=True))
        start = saved["step"]
        if start >= cfg.updates:
            raise ValueError("Set updates above the completed step when resuming")
    for step in range(start + 1, cfg.updates + 1):
        episodes, attempts = [], []
        for i in range(cfg.rollouts_per_rank):
            # Each attempt has an independent reproducible seed, including after resume.
            index = ((step - 1) * cfg.rollouts_per_rank + i) * world.size + world.rank
            seed = cfg.seed + index
            row = random.Random(seed).choice(rows)
            torch.manual_seed(seed)
            ep, record = collect(policy, row, verifier)
            episodes.append(ep)
            attempts.append(dict(record, step=step, seed=seed))
        append(args.out / f"rollouts-{world.rank}.jsonl", attempts)
        metrics = update(policy, optimizer, episodes, world)
        if world.rank == 0:
            metrics["step"] = step
            append(args.out / "train.jsonl", [metrics])
            print(json.dumps(metrics), flush=True)
            if step % cfg.save_every == 0 or step == cfg.updates:
                checkpoint(args.out, policy, optimizer, meta, step)
        world.barrier()


def summarize(attempts, k):
    groups = {}
    for a in attempts:
        groups.setdefault(a["id"], []).append(a)
    results = {}
    for name, group in sorted(groups.items()):
        group.sort(key=lambda x: x["sample"])
        if [a["sample"] for a in group] != list(range(k)):
            raise ValueError(f"Incomplete evaluation: {name}")
        correct = [a["status"] == "proved" for a in group]
        results[name] = dict(successes=sum(correct), first=correct[0], solved=any(correct))
    return dict(theorems=len(results), attempts=len(attempts), k=k,
                pass_at_1=mean(r["successes"] / k for r in results.values()),
                pass_at_k=mean(float(r["solved"]) for r in results.values()),
                statuses=dict(Counter(a["status"] for a in attempts)), by_id=results)


def evaluate(args, cfg, world):
    verifier, rows, policy, meta, _ = setup(args, cfg, world, args.split)
    local = []
    for j in range(world.rank, len(rows) * args.k, world.size):
        idx, sample = divmod(j, args.k)
        row = rows[idx]
        torch.manual_seed(cfg.seed + j)
        seq, n, body = policy.sample(row)
        verdict = verifier.check(row, body)
        attempt = dict(id=row["id"], sample=sample, seed=cfg.seed + j, proof=body,
                       tokens=seq.shape[1] - n, status=verdict.status, detail=verdict.detail)
        append(args.out / f"attempts-{world.rank}.jsonl", [attempt])
        local.append({key: attempt[key] for key in ("id", "sample", "status")})
    attempts = world.gather(local)
    if world.rank == 0:
        report = summarize(attempts, args.k)
        report.update(split=args.split, run=meta)
        write_json(args.out / "summary.json", report)
        print(json.dumps({k: v for k, v in report.items() if k not in ("by_id", "run")}))
    world.barrier()


def compare(base, tuned):
    a, b = [json.loads((root / "summary.json").read_text()) for root in (base, tuned)]
    if a["run"]["checkpoint"] or not b["run"]["checkpoint"]:
        raise ValueError("Expected a base evaluation followed by an adapter evaluation")
    for field in ("split", "k"):
        if a[field] != b[field]:
            raise ValueError(f"Incompatible {field}")
    for field in ("config", "dataset", "resolved_revision", "timeout", "lean_project"):
        if a["run"][field] != b["run"][field]:
            raise ValueError(f"Incompatible {field}")
    if a["run"].get("verifier_sha256") != b["run"].get("verifier_sha256"):
        raise ValueError("Incompatible verifier")
    if a["by_id"].keys() != b["by_id"].keys():
        raise ValueError("Different theorem sets")
    solved = [{name for name, r in x["by_id"].items() if r["solved"]} for x in (a, b)]
    result = dict(k=a["k"], split=a["split"], theorems=a["theorems"],
                  gained=sorted(solved[1] - solved[0]), lost=sorted(solved[0] - solved[1]))
    for key in ("pass_at_1", "pass_at_k"):
        result[key] = dict(base=a[key], tuned=b[key], delta_pp=100 * (b[key] - a[key]))
    return result
