# WG-RL-12 Meta_and_Hierarchical

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch09 (09_01~09_02) · Environments: CartPole, FrozenLake, FrozenLake8x8, FrozenLakeRandomMaps, Harlow, MountainCarContinuous, MountainCarContinuousPower

Meta-RL, hierarchical RL and curriculum learning.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| H19 | Curriculum Learning | - → easy-to-hard task ordering | [FrozenLakeRandomMaps](FrozenLakeRandomMaps/H19_Curriculum.py) | Planned | H-51 | V30 09_02 |
| H20 | Hierarchical RL (Options) | - → high-level policy chooses options | [FrozenLake8x8](FrozenLake8x8/H20_Option_Critic.py) | Planned | H-52 | V30 09_02 |
| P01 | Meta-Gradient RL (A2C) | F03 → meta-parameters tuned by gradients | [CartPole](CartPole/P01_Meta_Gradient_A2C.py)<br>[FrozenLake](FrozenLake/P01_Meta_Gradient_A2C.py) | Planned | P-01 | V30 09_01 |
| P02 | RL² (PPO) | F08 → recurrent policy adapts across episodes | [FrozenLakeRandomMaps](FrozenLakeRandomMaps/P02_RL2_PPO.py) | Planned | P-02 | V30 09_01 |
| P03 | SNAIL | P02 → temporal convolutions + attention | [FrozenLakeRandomMaps](FrozenLakeRandomMaps/P03_SNAIL.py) | Planned | P-03 | V30 09_01 |
| P04 | MAMBA | P02 + W → model-based meta-RL | [MountainCarContinuousPower](MountainCarContinuousPower/P04_MAMBA.py) | Planned | P-04 | V30 09_01 |
| P05 | MACAW | J04 → offline meta-RL, advantage weighting | [MountainCarContinuousPower](MountainCarContinuousPower/P05_MACAW.py) | Planned | P-05 | V30 09_01 |
| P06 | MAML | F01 → initialization that adapts in a few gradient steps | [FrozenLakeRandomMaps](FrozenLakeRandomMaps/P06_MAML.py) | Planned | P-06 | V30 09_01 |
| P07 | SPIRAL | - → self-play on zero-sum games | planned: - | Optional | P-07 | V30 09_01 |
| P08 | SiMPL | - → skill-based meta-policy learning | planned: - | Optional | P-08 | V30 09_01 |
| P09 | Pearl (library) | - → library overview, no algorithm code | planned: - | Theory only | P-09 | V30 09_01 |
| P10 | Harlow Visual Fixation Task | P02 → meta-RL on the Harlow task | [Harlow](Harlow/P10_Harlow.py) | Planned | P-10 | V30 09_01 |
| P11 | PEARL | F12 → probabilistic task embedding + SAC (off-policy meta-RL) | planned: MountainCarCont | Planned |  | V30 09_01 |
| P12 | VariBAD | P02 → VAE task belief + belief-conditioned policy | planned: FrozenLake | Planned |  | V30 09_01 |
| P13 | Online Policy Adaptation (RMA) | F08 → privileged environment encoder distilled into a history-based adaptation module | [MountainCarContinuousPower](MountainCarContinuousPower/P13_RMA.py) | Planned |  | V30 09_01 |
| P14 | HIRO | H20 → goal-conditioned two-level hierarchy with off-policy goal relabeling | planned: InvertedPendulum | Planned |  | V30 09_01 |
| P15 | HAC (Hierarchical Actor-Critic) | H20 → multi-level goal-conditioned policies with hindsight action and goal transitions | planned: FrozenLake | Planned |  | V30 09_01 |
| X01 | Progress & Compress (P&C) | F03 → per-task active column distilled into a knowledge base with online EWC | [CartPole](CartPole/X01_Progress_and_Compress.py) | Planned |  | V30 09_01 |
| X02 | CLEAR | M02 → IMPALA with behavior-cloning terms on replayed experience against forgetting | [CartPole](CartPole/X02_CLEAR.py) | Planned |  | V30 09_01 |
| X03 | CompoNet | F12 → a new policy module per task composing earlier modules through attention (SAC) | [MountainCarContinuous](MountainCarContinuous/X03_CompoNet.py) | Planned |  | V30 09_01 |
| X04 | HyperCRL | W12 → hypernetwork generating task-specific dynamics-model weights for MPC, regularized on earlier tasks | [MountainCarContinuous](MountainCarContinuous/X04_HyperCRL.py) | Planned |  | V30 09_01 |

14 of 21 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| CLEAR_CartPole | 5 | 0/5 | - | 149.738 | - |
| CompoNet_MountainCarContinuous | 5 | 2/5 | 216 | 14.690 | - |
| Curriculum_FrozenLakeRandomMaps | 5 | 0/5 | - | 0.360 | - |
| Harlow_Harlow | 5 | 0/5 | - | 4.514 | - |
| HyperCRL_MountainCarContinuous | 5 | 0/5 | - | 29.896 | - |
| MACAW_MountainCarContinuousPower | 5 | 0/5 | - | 89.314 | normalized 100.9, rule_return 91.1 |
| MAMBA_MountainCarContinuousPower | 5 | 1/5 | 118 | -26.317 | - |
| MAML_FrozenLakeRandomMaps | 5 | 5/5 | 8246 | 0.532 | - |
| Meta_Gradient_A2C_CartPole | 5 | 5/5 | 156 | 495.070 | - |
| Meta_Gradient_A2C_FrozenLake | 5 | 5/5 | 4289 | 0.998 | - |
| Option_Critic_FrozenLake8x8 | 5 | 5/5 | 4260 | 1.000 | - |
| Progress_and_Compress_CartPole | 5 | 0/5 | - | 50.796 | - |
| RL2_PPO_FrozenLakeRandomMaps | 5 | 5/5 | 30481 | 0.612 | - |
| RMA_MountainCarContinuousPower | 5 | 1/5 | 149 | 18.217 | normalized 41.71, rule_return 91.68 |
| SNAIL_FrozenLakeRandomMaps | 5 | 5/5 | 12548 | 0.568 | - |

Source: results/summary.csv; curves: results/curves/

## Learning check (1 seed, about 25% of the full budget)

A quick check that each model learns at all; not a benchmark result. Full tuning (seeds 0-2) and report runs (seeds 10-14) are planned for 2027.

| Run | Seed | First 10% mean | Final mean | Verdict | Basis |
|---|---|---|---|---|---|
| CLEAR_CartPole | 1 | 26.294 | 36.74 | learns | gain +10.45 |
| CompoNet_MountainCarContinuous | 1 | -32.727 | -19.47 | learns | gain +13.26 |
| Curriculum_FrozenLakeRandomMaps | 1 | 0.024 | 0.2 | learns | gain +0.18 |
| Harlow_Harlow | 1 | 2.976 | 4.3 | learns | gain +1.32 |
| HyperCRL_MountainCarContinuous | 1 | 67.759 | 43.141 | needs tuning (2027) | gain -24.62 |
| MACAW_MountainCarContinuousPower | 1 | 93.384 | 93.894 | learns | normalized 101.55 |
| MAMBA_MountainCarContinuousPower | 1 | -28.953 | -10.576 | learns | gain +18.38 |
| MAML_FrozenLakeRandomMaps | 1 | 0.121 | 0.56 | learns | threshold reached |
| Meta_Gradient_A2C_CartPole | 1 | 98.474 | 430.39 | learns | gain +331.92 |
| Meta_Gradient_A2C_FrozenLake | 1 | 0.023 | 0.94 | learns | threshold reached |
| Option_Critic_FrozenLake8x8 | 1 | 0.002 | 1.0 | learns | threshold reached |
| Progress_and_Compress_CartPole | 1 | 29.765 | 43.16 | learns | gain +13.40 |
| RL2_PPO_FrozenLakeRandomMaps | 1 | 0.36 | 0.77 | learns | threshold reached |
| RMA_MountainCarContinuousPower | 1 | -33.445 | -7.867 | needs tuning (2027) | normalized 26.56 |
| SNAIL_FrozenLakeRandomMaps | 1 | 0.325 | 0.63 | learns | threshold reached |

13 of 15 runs learn. Source: results/learning_check.csv

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-12_Meta_and_Hierarchical
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.
- Task distribution for RL², SNAIL, MAML and the curriculum: FrozenLake random maps (`generate_random_map`, p = 0.8, not slippery); a trial of RL² and SNAIL is 3 episodes on the same map with the memory kept across them.
- Harlow: a small reimplementation of the Harlow task (two new objects per episode, one rewarded throughout, 6 choices, positions shuffled); the return is the number of correct choices.
- MAML records the returns after one adaptation step; the curriculum records greedy evaluation episodes on 8 × 8 random maps only. The meta-gradient A2C learns the discount γ = σ(η). Option-Critic is tabular on FrozenLake 8 × 8.
- MAMBA and MACAW use MountainCarContinuous with the engine power drawn per task from [0.0009, 0.0021] (default 0.0015). MAMBA: a GRU task belief, a belief-conditioned world model and an actor-critic trained in imagination (simplified from the Dreamer-based original); a trial is 2 episodes. MACAW: offline meta-RL, MAML with advantage-weighted regression on fixed datasets per task (learned per-parameter step sizes of the original are not used); `--steps` counts meta-gradient steps, the recorded returns are adaptation tests on new tasks, and the judgment uses the normalized score against the random and rule policies of the test tasks.
- RMA (P13, Online Policy Adaptation) uses the same task distribution: phase 1 trains SAC with the privileged engine power through an encoder z = μ(e), phase 2 trains an adaptation module that estimates z from the last 30 (s, a) pairs; the judgment uses the normalized score of the deployed policy on new test tasks. SAC replaces the PPO of the original.
- Not implemented: SPIRAL and SiMPL (marked optional, need other environments), Pearl (a library, not an algorithm); the PEARL algorithm is listed separately (P11, planned).
- Continual RL (track X) trains on 4 tasks in sequence with an equal share of `--steps`: CartPole with changed pole length, push force and gravity (P&C, CLEAR) and MountainCarContinuous with engine power 0.0015, 0.0011, 0.0021, 0.0013 (CompoNet, HyperCRL). The recorded returns are those of the current task; after the last task every task is evaluated and summary.json adds task_returns_final and avg_all_tasks (forgetting). Simplifications: P&C uses A2C instead of A3C; CLEAR runs one actor with segments of 20 steps and reservoir replay; CompoNet adds one SAC policy module per task with attention over the earlier modules' outputs (task critics start fresh); HyperCRL plans with MPPI using a mechanical-energy bonus, as the MPPI model in RL_02.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### H19 Curriculum Learning

Parent: - · Change: easy-to-hard task ordering

```text
Input  : DQN on size-independent features (normalized position, distance to the goal, holes and walls around);   ◀
    curriculum of random-map sizes 4 × 4 → 6 × 6 → 8 × 8
Parameters : DQN parameters (double Q, target period C), advance threshold (success rate over 100 episodes)
for episode = 1, … until the step budget is used do
    Sample a random map of the current stage's size   ◀
    Run one ε-greedy episode, store transitions, double-DQN updates from replay
    if the success rate of the last 100 episodes ≥ threshold: move to the next (larger) stage   ◀
    every N episodes: greedy episodes on random maps of the target size (8 × 8); their returns are recorded   ◀
end for
```

### H20 Hierarchical RL (Options)

Parent: - · Change: high-level policy chooses options

```text
Input  : tables Q_Ω(s, ω), Q_U(s, ω, a), intra-option policies π_ω(a | s) = softmax(θ_{s,ω} / T), terminations β_ω(s) = σ(ϑ_{s,ω})   ◀
Parameters : options K, step sizes for critic, policy and terminations, deliberation cost ξ, ε, γ
for episode = 1, … until the step budget is used do
    ω ← ε-greedy on Q_Ω(s, ·)
    repeat: a ~ π_ω(· | s); observe r, s'
        Q_U(s, ω, a) += α (r + γ U(s', ω) − Q_U),  U(s', ω) = (1 − β_ω(s')) Q_Ω(s', ω) + β_ω(s') max_ω' Q_Ω(s', ω')   ◀
        θ += α_θ ∇ log π_ω(a | s) (Q_U(s, ω, a) − Q_Ω(s, ω))   (intra-option policy gradient)   ◀
        ϑ −= α_ϑ ∇ β_ω(s') (Q_Ω(s', ω) − max_ω' Q_Ω(s', ω') + ξ)   (termination gradient)   ◀
        with probability β_ω(s'): choose a new option ε-greedily;  s ← s'
end for
```

### P01 Meta-Gradient RL (A2C)

Parent: F03 · Change: meta-parameters tuned by gradients

```text
Input  : actor-critic θ (A2C);  meta-parameter η with γ = σ(η)   ◀
Parameters : rollout length n, inner step size α (SGD), meta learning rate β, outer discount γ̄
for iteration = 1, … until the step budget is used do
    τ: n steps with θ
    θ' = θ − α ∇_θ L_A2C(τ; θ, γ = σ(η))   (kept differentiable with respect to η)   ◀
    τ': the next n steps with θ'   ◀
    η ← η − β ∇_η L_PG(τ'; θ'(η), γ̄)   (policy-gradient loss with a fixed γ̄);  θ ← θ'   ◀
end for
```

### P02 RL² (PPO)

Parent: F08 · Change: recurrent policy adapts across episodes

```text
Input  : recurrent policy (GRU) π(a_t | x_1 … x_t), value V(x_1 … x_t);  x_t = (o_t, a_{t−1}, r_{t−1}, episode-start flag)   ◀
Parameters : B trials per update, PPO clip ε, epochs, γ, GAE λ, entropy weight
for iteration = 1, … until the step budget is used do
    Sample B tasks (task distribution: FrozenLake 4 × 4 random maps (holes differ per task, start (0, 0), goal (3, 3), not slippery)); a trial = E episodes on the same map   ◀
    Run every trial with the memory kept across its episodes (reset only between trials)   ◀
    GAE over the whole trial (episode ends inside a trial do not cut the return; the trial end does)
    PPO epochs on whole trials (sequences re-evaluated from their start)
end for
```

### P03 SNAIL

Parent: P02 · Change: temporal convolutions + attention

```text
Input  : SNAIL policy: causal attention → dense blocks of dilated causal convolutions → causal attention over x_1 … x_t   ◀
Parameters : B trials per update, PPO clip ε, epochs, γ, GAE λ, entropy weight
for iteration = 1, … until the step budget is used do
    Sample B tasks (task distribution: FrozenLake 4 × 4 random maps (holes differ per task, start (0, 0), goal (3, 3), not slippery)); a trial = E episodes on the same map   ◀
    Run every trial with the memory kept across its episodes (reset only between trials)   ◀
    GAE over the whole trial (episode ends inside a trial do not cut the return; the trial end does)
    PPO epochs on whole trials (sequences re-evaluated from their start)
end for
```

### P04 MAMBA

Parent: P02 + W · Change: model-based meta-RL

```text
Input  : task belief b (GRU over the transitions of the current trial), world model (Δs, r̂, ĉ) = f(s, a, b),   ◀
    actor π(a | s, b), critic V(s, b) with a target;  task distribution: MountainCarContinuous with engine power ~ U[0.0009, 0.0021] (default 0.0015)
Parameters : episodes per trial, imagination horizon H, γ, λ, segment length L, batch, train every U steps
while the step budget remains do
    Sample a task; run its episodes with a ~ π(· | s, b), updating b after every transition (b is not reset between the episodes);   ◀
        store the trial with the belief before each step; every U steps train on segments of stored trials:
        re-run b over a segment from its stored start, fit f(s, a, b) to (Δs, r, d) and the GRU through it   ◀
        Imagine H steps from the segment's (s, b) with f and π (b fixed during imagination)
        λ-returns with r̂, ĉ and the target critic
        Critic: regress V(s, b) on the λ-returns
        Actor: maximize the λ-returns by backpropagation through f (Dreamer V1 style)
end for
```

### P05 MACAW

Parent: J04 · Change: offline meta-RL, advantage weighting

```text
D_i ← fixed offline dataset of each training task i (random, rule and noisy-rule episodes, one third each);   ◀
    Monte-Carlo returns G;  task distribution: MountainCarContinuous with engine power ~ U[0.0009, 0.0021] (default 0.0015)
Input  : value V_φ(s), Gaussian policy π_θ(a | s) with an advantage-regression head A_θ(s, a)   ◀
Parameters : inner step sizes α_V, α_π, AWR temperature T and weight cap, advantage-head weight λ, meta-batch M, meta learning rate β
for k = 1, K do   (meta-gradient steps; no environment interaction for learning)
    for each of M training tasks: support batch B_s and query batch B_q from D_i
        φ' = φ − α_V ∇ (V_φ(s) − G)²;  θ' = θ − α_π ∇ [−w log π_θ(a | s) + λ (A_θ(s, a) − (G − V_φ'(s)))²],   ◀
            w = min(exp((G − V_φ'(s)) / T), w_max)   (on B_s)
        L_i = (V_φ'(s) − G)² − w log π_θ'(a | s)   (on B_q, gradients through the inner step)   ◀
    (φ, θ) ← (φ, θ) − β ∇ Σ_i L_i
    every N steps: new task, adapt on a small offline dataset of it, run the adapted policy (recorded returns)
end for
```

### P06 MAML

Parent: F01 · Change: initialization that adapts in a few gradient steps

```text
Input  : policy parameters θ (MLP on the one-hot position);  task distribution: FrozenLake 4 × 4 random maps (holes differ per task, start (0, 0), goal (3, 3), not slippery)   ◀
Parameters : meta-batch size M, episodes per task K, inner step size α, meta learning rate β, γ
for iteration = 1, … until the step budget is used do
    for each of M sampled tasks T_i do
        D_i ← K episodes with π_θ
        θ'_i = θ − α ∇_θ L_PG(D_i; θ)   (REINFORCE with a mean baseline; second-order unless first-order is set)   ◀
        D'_i ← K episodes with π_θ'_i   (these are the recorded returns: performance after one adaptation step)
    θ ← θ − β ∇_θ Σ_i L_PG(D'_i; θ'_i)   (Adam; the original uses TRPO for this step)   ◀
end for
```

### P10 Harlow Visual Fixation Task

Parent: P02 · Change: meta-RL on the Harlow task

```text
Input  : recurrent policy (GRU) as RL²;  x_t = (features of the left and right object, a_{t−1}, r_{t−1}, first-trial flag)   ◀
Parameters : B trials per update, PPO clip ε, epochs, γ, GAE λ, entropy weight
for iteration = 1, … until the step budget is used do
    Sample B episodes of the Harlow task: two new objects from the pool, one of them is rewarded for the whole episode (6 choices)   ◀
    Run every trial with the memory kept across its episodes (reset only between trials)   ◀
    GAE over the whole trial (episode ends inside a trial do not cut the return; the trial end does)
    PPO epochs on whole trials (sequences re-evaluated from their start)
end for
```

### P13 Online Policy Adaptation (RMA)

Parent: F08 · Change: privileged environment encoder distilled into a history-based adaptation module

```text
Input  : environment-factor encoder μ(e) → z (e = privileged engine power), base policy π(a | s, z) with SAC critics,   ◀
             adaptation module φ(s_{t−k:t−1}, a_{t−k:t−1}) → ẑ
Parameters : share of phase-1 steps, history length k, latent size, SAC α, τ, γ, |B|
Phase 1: for episodes on random tasks: act with π(s, μ(e)); SAC updates of π and the critics, μ trained   ◀
    through the critic loss
Phase 2: for episodes on random tasks: act with π(s, φ(history)) (π, μ frozen); update φ on ‖φ(history) − μ(e)‖²   ◀
Deploy on new tasks with ẑ = φ(history) (no access to e)
```

### X01 Progress & Compress (P&C)

Parent: F03 · Change: per-task active column distilled into a knowledge base with online EWC

```text
Input  : knowledge base KB (policy), active column (actor-critic with lateral connections from KB features)   ◀
Parameters : rollout n, γ, entropy coefficient, distillation steps, EWC weight λ and decay γ_F
for each task k = 1 … K in the sequence do
    Progress: re-initialize the active column and train it with A2C on task k (KB frozen)   ◀
    Compress: train KB on KL(π_active ‖ π_KB) over task-k states + λ Σ F (θ_KB − θ*)²   ◀
    Online EWC: F ← γ_F F + F_k (diagonal Fisher of KB on task k), θ* ← θ_KB   ◀
end for
After the last task: evaluate on every task (per-task returns, average) to measure forgetting   ◀
```

### X02 CLEAR

Parent: M02 · Change: IMPALA with behavior-cloning terms on replayed experience against forgetting

```text
Input  : actor-critic π_θ, V_θ; replay buffer of past segments with behavior logits μ and values V_μ (reservoir)   ◀
Parameters : segment length T, segments per batch B, γ, entropy, cloning weights λ_π, λ_V
for each task k = 1 … K in the sequence do
    Collect B segments of T steps with π_θ on task k; store them with μ and V_μ
    Batch = the B new segments + B segments sampled from the replay buffer   ◀
    V-trace targets v_s and advantages ρ_t (r_t + γ v_{s,t+1} − V(s_t)) over the batch
    IMPALA loss + on replayed segments λ_π KL(μ ‖ π_θ) + λ_V (V_θ − V_μ)²   ◀
end for
After the last task: evaluate on every task (per-task returns, average) to measure forgetting   ◀
```

### X03 CompoNet

Parent: F12 · Change: a new policy module per task composing earlier modules through attention (SAC)

```text
Input  : growing actor, one module per task (attention over earlier modules' outputs + internal policy); SAC critics per task   ◀
Parameters : SAC α, τ, γ, |B|, warm-up steps per task
for each task k = 1 … K in the sequence do
    Add module k: query from s, keys from the outputs of modules 1 … k−1; freeze earlier modules   ◀
    a ~ π_k(· | s) (random during the warm-up); store the transition
    SAC update of module k and the task-k critics   ◀
end for
After the last task: module k on task k for every k (earlier modules are frozen, so no forgetting by design)   ◀
```

### X04 HyperCRL

Parent: W12 · Change: hypernetwork generating task-specific dynamics-model weights for MPC, regularized on earlier tasks

```text
Input  : hypernetwork H(e_k) → weights of the dynamics model f_k(s, a), task embeddings e_k, MPPI planner   ◀
Parameters : horizon, samples K, σ, λ, energy coefficient, regularizer β
for each task k = 1 … K in the sequence do
    Episode on task k: random actions first, then MPPI with f_k (score Σ r̂ + c_E · mechanical energy)   ◀
    Fit f_k on task-k data;  loss + β Σ_{j<k} ‖H(e_j) − W*_j‖²  (keeps earlier task models)   ◀
    W*_k ← H(e_k)   ◀
end for
After the last task: evaluate on every task (per-task returns, average) to measure forgetting   ◀
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
