# Verification notes

## Local tests

Run `python -m pytest -q`. Tests exercise Lean acceptance and axiom checks, rejection of placeholders, reference verification, response token alignment, PPO clipping, GAE, GRPO group normalisation, KL penalties, supervised updates, the deterministic corpus split, checkpoint reload, and resume. A tiny random Llama allows the optimisation paths to run offline.

## Initial distributed experiment

The initial 19-exercise experiment used 11 training, three validation and five test exercises. The 100-update run completed on five NVIDIA A30 GPUs. Local replay of 860 distinct theorem–proof pairs matched all 2,128 recorded verdicts, including 2,000 training attempts and 128 validation and test attempts. The downloaded adapter, critic and optimiser matched the cluster SHA-256 digests. The [training CSV](results/initial/training.csv) contains all 100 update metrics.

The earlier three-update pilot exposed a verifier false rejection when a Lean line comment contained backticks. The current verifier removes line comments before filtering and compiling the same text. All primary comparisons use the same verifier for the base and adapted policies.

## Composition study

The initial CPU verification passed all 672 reference proofs independently on macOS and Linux. Every split is generated deterministically. Compare `python -m study.generate` output with SHA-256 `c83a54b586c50353996e3b050ea37c54199c4846e4bf559127600e7f07248949`. All 512 training prompts appear exactly once per run. Evaluation prompts are stripped of their reference proofs.

The study records every sampled outcome, including unsuccessful proofs, timeouts and filtered attempts. Replaying a saved run compiles each distinct theorem–proof pair once per verification phase and checks it against the recorded verdicts. For distributed replay, each pair hashes to a single shard. The audit fails on a verdict mismatch.

### Replay audit

| Phase | Attempts | Distinct statement and proof pairs within phase |
|---|---:|---:|
| Primary, including RL training | 19,968 | 8,619 |
| Longer test | 6,144 | 3,139 |

The primary phase contains 12,288 PPO and GRPO training rollouts, 1,536 validation attempts and 6,144 test attempts. Supervised training uses the preverified references. The second phase repeats testing at 384 tokens. Some pairs recur between phases.

During each phase's first replay, the same failed tactic for `parallel_test_015` exceeded the 20-second wall limit on a CPU worker. It had been recorded as invalid in both original evaluations. Replaying the affected shard with a 120-second limit confirmed the original verdict in both phases. All 26,112 outcomes matched after the retry. No reward, success count or checkpoint changed. The [first reports](results/replay/first-pass) and [final reports](results/replay) retain this distinction. Only the affected shards used the longer timeout.

Run `python -m study.check_replay` to validate the 16 final reports against the published training and evaluation tables. This compares counts. Full Lean replay requires the tactic bodies from a training run. The public [example proofs](examples) can be checked directly with Lean.

## Interpretation

Formal verification checks whether a tactic proves the supplied statement using the stated assumptions. It does not establish that a synthetic formalisation models every concept of differential geometry. Repeated proof templates and shared operators make this a test of rule composition. The seeds capture optimisation and sampling variability on the same exercises.
