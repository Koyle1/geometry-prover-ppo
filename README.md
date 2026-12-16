# Lean proof generation with verifiable rewards

Can a 7B language model combine familiar mathematical rules in longer expressions after post-training? This repository compares supervised fine-tuning (SFT), proximal policy optimisation (PPO) and group relative policy optimisation (GRPO) against the frozen DeepSeek-Prover-V2-7B model. Lean 4 checks the generated proofs.

## Results on 128 held-out theorems

**The ranking changed with the answer budget.** SFT solved 86.46% of test statements within four attempts at 160 tokens. In a follow-up at 384 tokens, GRPO solved 94.79% and PPO solved 92.19%. SFT still generated much shorter responses, averaging 39 tokens compared with 176 for either RL method.

![Pass@4 and fraction of generations at the length limit at 160 and 384 tokens](figures/budgets.png)

### Primary evaluation at 160 tokens

PPO improved Pass@4 by 37.76 percentage points over the frozen model. GRPO finished within 0.27 points of PPO. Their ordering changed across seeds, so this study gives little reason to prefer either RL method.

| Model | Pass@1 | Pass@4 | Attempts reaching 160 tokens |
|---|---:|---:|---:|
| Frozen base | 6.25 ± 0.90% | 14.84 ± 1.56% | 85.22% |
| SFT | **66.28 ± 1.13%** | **86.46 ± 1.80%** | 0.26% |
| PPO | 42.64 ± 2.74% | 52.60 ± 0.90% | 58.33% |
| GRPO | 41.86 ± 2.43% | 52.34 ± 2.07% | 60.81% |

Pass@1 estimates the probability of one successful draw from the fraction of all sampled proofs Lean accepted. Pass@4 counts theorems solved at least once in four draws. The table shows means ± sample standard deviations across three seeds. Each seed uses the same 128 test statements, with four attempts per statement. The last column pools 1,536 attempts per model.

![Bars show mean test success at 160 tokens. Dots show the three seed scores.](figures/evaluation.png)

### Follow-up evaluation at 384 tokens

Because 85.22% of base attempts reached the original limit, we repeated the test with a 384-token cap. This post hoc check used the same final weights and draw schedule. Both RL methods gained over 39 percentage points in Pass@4. The base also improved, which makes the matching baseline at each budget important.

| Model | Pass@1 | Pass@4 | Mean generated tokens | Attempts reaching 384 tokens |
|---|---:|---:|---:|---:|
| Frozen base | 16.54 ± 0.69% | 36.46 ± 2.74% | 270.2 | 30.01% |
| SFT | 66.34 ± 1.24% | 86.72 ± 2.07% | 39.3 | 0.00% |
| PPO | 80.21 ± 4.12% | 92.19 ± 1.35% | 176.2 | 1.95% |
| GRPO | **82.10 ± 1.08%** | **94.79 ± 1.97%** | 176.0 | 0.72% |

These results describe a trade-off between proof success and generation length on synthetic tasks. The 384-token run reused the test set. Reaching the cap does not by itself establish that an attempt would have succeeded with more tokens.

### How much does script reuse explain?

Of 128 test statements, 56 share a reference tactic script with training. On the other 72 at 160 tokens, SFT solved 79.63% within four attempts, PPO 50.93%, GRPO 50.46% and the base model 21.30%. Trying the four most frequent training scripts for the corresponding family solved 4 of these 72. At 384 tokens on those same 72 targets, GRPO reached 91.20%, PPO 87.96%, SFT 80.09% and the base 43.98%. This split checks exact text overlap. Other scripts can express the same strategy.

[Per-seed scores](results/scores.csv) · [Results by family and proof overlap](results/breakdown.csv) · [Evaluation attempts](results/attempts.csv) · [Verification notes](VERIFICATION.md)

## Training and examples

![Training acceptance for PPO and GRPO, and response-token loss for SFT](figures/training.png)

Each point averages four consecutive updates. Faint lines show individual seeds. The RL curves measure verified proof acceptance on training rollouts. SFT loss is the mean negative log likelihood of reference tokens during the second optimisation pass. The [training CSV](results/training.csv) contains all 576 batch records.

The example files contain the full Lean context and a generated proof. Run `lean examples/ppo.lean` to check the pushforward example and print its axiom dependencies. The [selection script](study/examples.py) chooses short successful proofs from seed 41, favouring different families. These examples illustrate how the models use the hypotheses.

| Model | Lean example |
|---|---|
| Frozen base | [Pullback and exterior derivative](examples/base.lean) |
| SFT | [Involution of the adjoint](examples/sft.lean) |
| PPO | [Pushforward of a curvature expression](examples/ppo.lean) |
| GRPO | [Lie derivative and the product rule](examples/grpo.lean) |

## Study design

The [dataset](data/composition.jsonl) contains 672 distinct synthetic statements derived from eight families of algebraic laws used in differential geometry. Each problem supplies its assumptions explicitly. The train, validation and test splits contain 512, 32 and 128 statements respectively. Their input expressions have two to four, five and six operations. The task tests compositional generalisation within familiar families. The statements are generated exercises, and several admit the same short proof script.

Each method starts from the same pretrained weights. The nine runs pair three methods with seeds 41, 137 and 313. Each run sees the 512 training prompts once in 64 batches. SFT gets one reference completion per statement. The two RL methods sample four completions per prompt. Matching prompts and optimiser schedules leaves differences in supervision and compute. [Read the full protocol](docs/protocol.md).

## Reproduce the study

### Check the published numbers without a GPU

Run `python -m study.breakdown` from the repository root with Python 3.11 or newer. It uses only the standard library to recompute scores from individual outcomes, check the reported seed statistics and rebuild the family and overlap table. Run `python -m study.check_replay` to reconcile the replay reports with evaluation and training counts. With Matplotlib and NumPy installed, run `python figures/gen_fig_study.py` to regenerate the PNG and PDF figures.

### Prepare the data and model environment

Use Python 3.11 or 3.12 and [Elan](https://github.com/leanprover/elan). Run commands in the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,plots]'
elan toolchain install leanprover/lean4:v4.30.0
python -m pytest -q
python -m study.generate
python -m geometry_ppo prepare --source data/composition.jsonl --data prepared-study --workers 6 --timeout 120
```

Preparation checks every reference with Lean, rejects duplicate statements and records hashes for proof-free input splits. To run a small integration check without 7B weights, use `bash scripts/run.sh smoke`. That profile uses a tiny random Llama and the separate 19-exercise starter corpus.

### Single GPU

The study ran on one NVIDIA L40S per job with PyTorch 2.8.0, Transformers 4.57.3, PEFT 0.18.0 and Lean 4.30.0. Use a BF16-capable GPU and a CUDA build of PyTorch. The model revision is pinned in [configs/study.json](configs/study.json). Review the [upstream model licence](https://huggingface.co/deepseek-ai/DeepSeek-Prover-V2-7B#6-license). If compute nodes are offline, cache the pinned model revision before starting jobs.

```bash
for seed in 41 137 313; do
  for method in sft ppo grpo; do
    python -m study.run --method "$method" --seed "$seed" --out "runs/study/$method-$seed"
  done
done
python -m study.analyze
```

Each SFT job evaluates the frozen base model before its first update. The three methods share the same validation and test sampling schedule. The primary comparison uses a 160-token response budget. A secondary check increases this to 384 using the saved final weights.

```bash
for seed in 41 137 313; do
  for method in sft ppo grpo; do
    python -m study.extended --method "$method" --seed "$seed"
  done
done
python -m study.analyze --extended
python -m study.replay --training --workers 6 --timeout 120
python -m study.frequency
python -m study.breakdown
python -m study.examples
python figures/gen_fig_study.py
```

### Slurm

Adapt partition and resource names to your cluster. The job scripts activate the project virtual environment or source an optional local `cluster-env.sh`. Start in a fresh run directory. The array maps each index to one method and seed. The following commands include reference verification and both evaluation budgets.

```bash
prep=$(sbatch --parsable scripts/study-prepare.slurm)
study=$(sbatch --parsable --dependency=afterok:$prep scripts/study.slurm)
long=$(sbatch --parsable --dependency=afterok:$study scripts/study-extended.slurm)
sbatch --dependency=afterok:$study --export=ALL,PHASE=primary scripts/study-replay.slurm
sbatch --dependency=afterok:$long --export=ALL,PHASE=extended scripts/study-replay.slurm
```

After the jobs finish, run `python -m study.analyze --extended`, then the frequency, breakdown, examples and figure commands above. The [analysis code](study/analyze.py) checks matching seeds, prompt order, split hashes, rewards, token counts and saved scores.

## Earlier five-GPU run

A separate experiment used five A30 GPUs, 100 PPO updates, 2,000 rollouts and 11 training statements. On five test statements the model solved three within eight attempts, compared with two for the base model. The new success was [curvature on a parallel field](reports/parallel_curvature.lean). One extra solved theorem changes Pass@8 by 20 percentage points in that experiment. The smaller study uses different data, generation limits and sampling budgets.

![Acceptance by training block and test success at different sample budgets](figures/initial.png)

The initial study's [training data](results/initial/training.csv) and [evaluation summary](results/initial/evaluation.json) reproduce this plot. Pass@2 and Pass@4 use the probability of at least one success in a subset of the eight draws, sampled without replacement. [Verification notes](VERIFICATION.md) describe the checks.

## Verification and safety

The verifier compiles a trusted declaration with an extracted tactic body and inspects its axiom dependencies. It rejects placeholders and certain metaprogramming constructs. Filtering can reject valid Lean code. Generated code may execute during elaboration. Run it in an isolated, unprivileged environment without credentials or network access. The verifier's text filter, memory limit and timeout do not provide operating-system isolation.

The implementation and documentation were developed with AI assistance. This repository distributes source, generated exercises and lightweight results. Model weights, private cluster configuration, full checkpoints and raw scheduler logs are excluded.
