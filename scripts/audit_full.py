"""Audit a downloaded five-A30 run and replay each distinct Lean submission."""
import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file

from geometry_ppo.data import read_rows
from geometry_ppo.experiment import compare, summarize
from geometry_ppo.lean import Verifier


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def attempts(path, prefix):
    return [s for f in sorted(path.glob(prefix + '-*.jsonl')) for s in read_rows(f)]


def pass_at_k(n, c, k):
    """Probability that at least one of k draws without replacement is correct."""
    return 1 - math.comb(n-c, k)/math.comb(n, k)


def audit(root, workers=4):
    torch.set_num_threads(1)
    train = root / 'train'
    meta = read(train / 'run.json')
    cfg = meta['config']
    require(meta['world_size'] == 5 and 'A30' in meta['device'], 'Wrong allocation')
    require(cfg['updates'] == 100 and cfg['rollouts_per_rank'] == 4, 'Wrong budget')
    require(meta['verifier_sha256'] == sha(Path(__file__).resolve().parents[1] / 'geometry_ppo/lean.py'),
            'Replay verifier differs from cluster version')
    require(meta['dataset'] == read(root / 'prepared/manifest.json'), 'Wrong manifest')
    rows, split_ids = {}, {}
    for split in ('train', 'validation', 'test'):
        file = root / 'prepared' / f'{split}.jsonl'
        require(sha(file) == meta['dataset']['sha256'][split], 'Dataset hash mismatch')
        ids = []
        for row in read_rows(file):
            require(row['id'] not in rows and 'proof' not in row, 'Split contamination')
            rows[row['id']] = row
            ids.append(row['id'])
        split_ids[split] = ids
    verifier = Verifier(timeout=meta['timeout'])
    report = dict(replay_lean=verifier.version, phases={}, comparisons={})
    phases = {'train': attempts(train, 'rollouts')}
    episodes = sorted(phases['train'], key=lambda x:x['seed'])
    n = cfg['rollouts_per_rank'] * meta['world_size']
    require(len(episodes) == cfg['updates'] * n, 'Missing training attempts')
    for i, episode in enumerate(episodes):
        seed = cfg['seed'] + i
        require(episode['step'] == i//n + 1 and episode['seed'] == seed and
                episode['id'] == random.Random(seed).choice(split_ids['train']), 'Wrong rollout')
    updates = read_rows(train / 'train.jsonl')
    require(len(updates) == cfg['updates'], 'Missing update')
    for i, u in enumerate(updates):
        batch = episodes[i*n:(i+1)*n]
        require(u['step'] == i + 1 and all(math.isfinite(x) for x in u.values()), 'Invalid update')
        require(u['tokens'] == sum(r['tokens'] for r in batch), 'Wrong token total')
        require(math.isclose(u['reward'], sum(r['status']=='proved' for r in batch)/n), 'Wrong reward')
    report['training'] = dict(updates=len(updates), tokens=sum(u['tokens'] for u in updates),
                              mean_reward=statistics.mean(u['reward'] for u in updates),
                              rewards_by_ten=[statistics.mean(u['reward'] for u in updates[i:i+10])
                                              for i in range(0,len(updates),10)])
    for split, prefix in [('test',''),('validation','validation-')]:
        comp = compare(root / (prefix+'base'), root / (prefix+'tuned'))
        require(comp == read(root / (prefix+'comparison.json')), 'Comparison mismatch')
        k = comp['k']
        require(k == 8 and comp['split'] == split, 'Wrong evaluation protocol')
        expected = [(name, j, cfg['seed'] + k*i + j)
                    for i,name in enumerate(split_ids[split]) for j in range(k)]
        by_id, rates, paired = {}, {}, {}
        for arm in ('base','tuned'):
            folder = root / (prefix+arm)
            s = read(folder / 'summary.json')
            require(s['run']['config'] == cfg and s['run']['dataset'] == meta['dataset'] and
                    s['run']['resolved_revision'] == meta['resolved_revision'] and
                    s['run']['verifier_sha256'] == meta['verifier_sha256'], 'Evaluation mismatch')
            if arm == 'tuned':
                require(Path(s['run']['checkpoint']).name == 'step-000100', 'Wrong checkpoint')
            sample = sorted(attempts(folder, 'attempts'), key=lambda r:r['seed'])
            require([(r['id'],r['sample'],r['seed']) for r in sample] == expected, 'Unpaired samples')
            phases[prefix+arm] = sample
            paired[arm] = sample
            recalculated = summarize(sample, k)
            require(all(s[key] == v for key,v in recalculated.items()), 'Summary mismatch')
            by_id[arm] = {name:r['successes'] for name,r in s['by_id'].items()}
            rates[arm] = {str(budget):statistics.mean(pass_at_k(k,c,budget)
                          for c in by_id[arm].values()) for budget in (1,2,4,8)}
        report['comparisons'][split] = dict(official=comp, successes=by_id, pass_at=rates,
            unchanged_proofs=sum(a['proof']==b['proof'] for a,b in zip(paired['base'],paired['tuned'])),
            gained_samples=sum(a['status']!='proved' and b['status']=='proved'
                               for a,b in zip(paired['base'],paired['tuned'])),
            lost_samples=sum(a['status']=='proved' and b['status']!='proved'
                             for a,b in zip(paired['base'],paired['tuned'])))
    ckpt = train / 'step-000100'
    require(read(ckpt / 'run.json') == dict(meta,step=100), 'Checkpoint metadata mismatch')
    weights = load_file(str(ckpt / 'adapter_model.safetensors'))
    require(all(t.isfinite().all() for t in weights.values()), 'Non-finite adapter')
    report['nonzero_lora_B'] = sum(int(t.abs().max()>0) for name,t in weights.items() if 'lora_B' in name)
    require(report['nonzero_lora_B'] == 120, 'Missing adapter updates')
    report['checkpoint_sha256'] = {name:sha(ckpt/name) for name in
                                     ('adapter_model.safetensors','critic.safetensors','optimizer.pt')}
    cache = {}
    for phase in ('base','tuned','validation-base','validation-tuned','train'):
        records = phases[phase]
        new = sorted({(s['id'],s['proof']) for s in records} - cache.keys())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            checked = pool.map(lambda key: verifier.check(rows[key[0]],key[1]).status, new)
            cache.update(zip(new,checked))
        mismatch = [dict(seed=s['seed'],id=s['id'],cluster=s['status'],local=cache[s['id'],s['proof']])
                    for s in records if cache[s['id'],s['proof']]!=s['status']]
        report['phases'][phase] = dict(attempts=len(records), statuses=dict(Counter(s['status'] for s in records)),
            unique_theorems=len({s['id'] for s in records}), mean_tokens=statistics.mean(s['tokens'] for s in records),
            at_limit=sum(s['tokens']==cfg['max_new'] for s in records), replay_mismatches=mismatch)
        print(phase, len(records), 'attempts,',len(new),'new distinct proofs,',len(mismatch),'mismatches',flush=True)
    report['distinct_replays'] = len(cache)
    (root/'audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    audit(args.run,args.workers)
