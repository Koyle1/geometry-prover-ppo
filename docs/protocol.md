# Experimental protocol

## Question

How well does each method combine familiar algebraic laws in longer Lean proofs? All eight families are present in every split. Test expressions contain more operations than all training expressions. Generalisation to unseen families or research-level geometry is outside this design.

## Data

The deterministic [generator](../study/generate.py) builds expression trees. Each internal node is an operation. Leaves cycle through a fixed sequence of variable names. Trees are unique within each family, and the 672 statement strings are distinct. Source records include the typed preamble, statement, operation tree, split and reference tactic body. The eight families model pushforwards, pullbacks, Lie and directional derivatives, closure of parallel sections and smooth fields, adjoints, and metric pairings.

| Split | Operations per tree | Statements per family | Total |
|---|---:|---:|---:|
| Train | 2–4 | 64 | 512 |
| Validation | 5 | 4 | 32 |
| Test | 6 | 16 | 128 |

The laws are explicit hypotheses of a structure. For example, an exercise may assume a derivative satisfies linearity and the product rule and ask for the derivative of a nested product. There is no imported library theorem giving the answer. Many goals admit short simplification proofs. There are 333 unique training reference scripts, and 56 of 128 test statements share a reference script with training. The evaluation measures expression composition under shared proof patterns. A frequency baseline can therefore be informative.

Preparation verifies each reference with Lean, rejects duplicate IDs and repeated whitespace-normalised statements, then removes all reference proofs from the prompt files. SFT retrieves training proofs by ID from the source with the matching hash. Both RL methods use generated attempts exclusively. The verifier removes Lean line comments, filters disallowed constructs, elaborates the fixed target with the generated tactic body, and checks its axioms. The allow-list is propext, Classical.choice and Quot.sound. See the [verifier](../geometry_ppo/lean.py) for limits and rejection rules.

## Paired design

All methods initialise from [DeepSeek-Prover-V2-7B](https://huggingface.co/deepseek-ai/DeepSeek-Prover-V2-7B/tree/a8d9e14432b2e8dd9df2a4d4e70f1ba9bc8d9b7b) with zero effective LoRA updates. The base is evaluated once per seed before SFT. No pilot weights are reused. The three seeds are 41, 137 and 313. Within a seed, each arm uses the same permutation of 512 prompts, eight per update, for 64 updates. There are two optimisation passes over each batch. LoRA targets query, key, value and output projections at rank 16 with scale 32. The actor learning rate is 1e-5. Optimisation uses AdamW with zero weight decay and a gradient norm limit of one.

| Arm | Data per statement | Objective |
|---|---|---|
| SFT | One verified reference in a fenced Lean block | Response-token cross entropy, including EOS |
| PPO | Four on-policy responses | Clipped token objective with GAE and a learned scalar critic |
| GRPO | Four on-policy responses | Clipped objective with group-standardised outcomes, sequence averaging and a reference KL penalty |

The RL reward is one for a verified proof and zero otherwise. PPO uses a sampled log-ratio penalty, a 1e-4 critic learning rate, GAE λ of 0.98, undiscounted returns and token-weighted advantage normalisation. GRPO uses within-prompt population standard deviation with an epsilon of 1e-4 and the nonnegative estimator exp(log ref − log policy) − (log ref − log policy) − 1. Its policy gradient is zero for a group of identical rewards. Both methods clip ratios at 0.2 with a KL coefficient of 0.02. The frozen backbone with LoRA disabled supplies reference log probabilities.

The methods match training statements, schedule and actor learning rate. They differ in supervision, number of response tokens and compute. Each SFT run sees 512 reference completions. Each RL run samples 2,048 completions. SFT never receives evaluation references.

## Evaluation and uncertainty

The final weights after update 64 are evaluated without checkpoint selection. Each arm gets four draws per theorem at temperature 0.9 and a 160-token response limit. The limit covers all reference completions, but a model may repeat the target or generate longer explanations. A truncated attempt is judged as submitted. The exported table reports attempts reaching the cap. One batch seed governs eight prompts with four contiguous draws per prompt. Pairing uses the same seed, statement, batch and draw position across arms. Different sequence lengths can change the random number stream.

Pass@1 is the fraction of all samples Lean accepts. Pass@4 is the fraction of statements with at least one successful attempt. Reported means and sample standard deviations describe three independently seeded runs on the same 128 test statements. These are descriptive statistics. Attempts for a statement are correlated, and the families and seeds are too few to support broad claims.

## Reproduction

The [configuration](../configs/study.json) fixes the checkpoint, generation limits and optimisation parameters. The training scripts expect the repository root as the working directory. Hardware, batching, CUDA kernels and library versions can cause numeric differences. Raw run directories and model weights are excluded from Git. The public CSV tables contain the outcomes needed to recompute the comparisons without cluster access.

## Secondary response-budget check

Early base-model generations frequently reached the primary 160-token limit. A second evaluation was added after observing that behaviour. All methods use their existing step-64 weights, the same test examples and draw schedule, and a 384-token cap. The base is evaluated with the adapter disabled. This post hoc diagnostic checks sensitivity to answer length. The 160-token comparison remains primary.

## Additional controls and compute

The [frequency control](../study/frequency.py) counts exact training scripts separately for each family and breaks ties lexicographically. Given a test statement's family, it tries the four most frequent distinct scripts in rank order, without using the target's reference proof. Lean accepted the first ranked script on 4 of 128 statements and at least one of the first four on 22 of 128. For this deterministic control, the two metric columns in [the breakdown](../results/breakdown.csv) mean top-one and top-four coverage. Language model Pass@1 averages all four stochastic draws.

The overlap analysis uses an exact string comparison of the supplied reference against all training references. Among 56 shared-script targets, SFT reached 95.24% Pass@4 at 160 tokens. Among 72 other targets it reached 79.63%. The two groups differ in family composition and difficulty. These figures cannot isolate the causal effect of script overlap.

Each of the nine primary jobs occupied one L40S. Their recorded elapsed times totalled 4.105 GPU-hours, including model loading, training, checkpoint writes, verification waits and evaluation. SFT jobs also include the frozen baseline. The three seeds together contributed 47,151 SFT reference tokens, 859,859 PPO rollout tokens and 864,825 GRPO rollout tokens, excluding prompts and counting each completion once before optimisation. Every batch had two optimiser steps, giving 128 optimiser steps per run across 64 batches. The 384-token check consumed a further 1.345 L40S GPU-hours, giving 5.450 GPU-hours for the two sets of jobs. This excludes CPU-only verification jobs, the earlier A30 run and development work.

## Table guide

- [Protocol](../results/protocol.json) contains the model revision, data hashes, hardware, verifier hash and shared configuration.
- [Scores](../results/scores.csv) contains one row per method, seed and evaluation split. The split names are `validation` and `test` for the primary budget and `extended` for the longer test.
- [Attempts](../results/attempts.csv) contains the verdict, token count and sampling coordinates for every evaluation attempt. Sample indices start at zero. The public file omits generated text. Four standalone [examples](../examples) include tactic bodies.
- [Training](../results/training.csv) records step, token count, loss, gradient norm and, for RL, mean reward and sampled log ratio. The loss is the second pass over that batch. The three objectives have different scales.
- [Breakdown](../results/breakdown.csv) reports averages over all seeds for each family, exact reference overlap group and the full test split. Rows for the frequency control use [these Lean outcomes](../results/frequency.csv).
