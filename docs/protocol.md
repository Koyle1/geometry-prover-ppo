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
