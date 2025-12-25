# Project Overview

<p align="center">
  <img src="resources/picture_lead.png" alt="BipedalWalker-v3">
</p>

This project implements Proximal Policy Optimization (PPO) to train a bipedal walking agent in the BipedalWalker-v3 environment from Gymnasium. The codebase includes training routines, evaluation methods, ablation studies, and hyperparameter tuning.

---

# Key Components

## Training
- Configurable PPO training `train_bipedal_walker()`with parallel environment support using SubprocVecEnv
- Observation and reward normalization via VecNormalize
- Tensorboard logging and periodic model evaluation
- Seed management for reproducibility

## Configuration through the `TrainingConfig` class
- PPO hyperparameters: learning rate, discount factor (γ=0.99), GAE parameter (λ=0.95)
- Network architecture: separate policy and value networks with 256 hidden units
- Training defaults: 2M timesteps, 4 parallel environments

## Evaluation & Visualization
- `evaluate_or_render()`: Run multiple episodes and compute mean reward statistics
- `evaluate_or_render(record_video=True)`: Capture agent behavior as MP4 video using rgb_array rendering
- Tensorboard integration for training curves and performance tracking

## Ablation Study (`ablation_study`)
Tests impact of key PPO components:
- GAE advantage estimation
- Entropy regularization
- Gradient clipping

## Hyperparameter Tuning (`hyperparameter_tuning`)
Randomized search over learning rate, clip range, GAE lambda, gamma, and entropy coefficient with mean reward evaluation.

---

# Usage

Train a model with default settings:
```python
model = train_bipedal_walker(experiment=True, seed=0)
```

Evaluate and save video:
```python
evaluate_or_render(model, n_iter=3)
record_video(model, video_path='./videos/walker.mp4')
```

Run hyperparameter tuning and train final model:
```python
results = hyperparameter_tuning(param_distrib, n_iter=5)
model = train_bipedal_walker(experiment=False, **results.iloc[0].drop(labels="mean_reward").to_dict())
```

---

# Background information
## Data Reuse: VPG vs PPO
TLDR: PPO allows for data reuse, leading to higher sample efficiency.

In Vanilla Policy Gradient, the policy gradient is estimated via 
$$
 \nabla J(\theta) = \mathbb{E} [ \nabla \log \pi_\theta (a | s) \cdot A(s,a)],
$$
and the expectation is under the current policy. Once the policy is updated, the trajectories are "out-of-date" and have to be discarded for new ones.

In Proximal Policy Optimization, the ratio $\pi_\theta(a | s) / \pi_{\theta_{old}} (a | s)$ is used, which allows trajectory data from the old policy to be used, so long as the new policy is close enough to the old one, which PPO ensures through clipping.


PPO does not learn from temporal sequences. It learns from individual transitions (s_t, a_t, advantage_t, return_t). The advantage encodes the information about the expected return of the trajectory, allowing the individual transitions to become independent training samples.

The rollout buffer can be split into minibatches for gradient descent via Adam. Since there is no temporal dependence, the data can be shuffled to reduce the correlation between consecutive samples.

## PPO vs VPG:

- Stability / trust-region behavior: PPO’s clipping (or KL penalty variant) prevents very large policy updates; VPG has no built-in trust-region so it can be unstable unless stepsizes are tiny.

- Sample efficiency: PPO re-uses collected trajectories for several epochs and mini-batches (higher sample efficiency). VPG typically does a single update per sample batch.

- Variance reduction: Both can use baselines/advantage estimators (e.g., GAE). VPG without a baseline has very high variance. PPO implementations almost always use a learned value (critic) + GAE.

- Compute vs simplicity: VPG is simpler and cheaper per update; PPO costs more computation (multiple epochs, minibatches) but gives much better empirical performance on many problems.

- Hyperparameter sensitivity: VPG needs careful LR and normalization; PPO is more forgiving (partly why it’s a default choice).
