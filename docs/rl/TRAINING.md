# Stage 4: Verifiable Reasoning RL (GRPO) Training Guide

Stage 4 applies **Group Relative Policy Optimization (GRPO)** with verifiable rewards to the post-SFT or post-DPO foundation model checkpoint.

The model explores multiple reasoning trajectories per problem, receives deterministic feedback from automated verifiers (unit tests, math equality, tool call schemas, constraints), and updates policy weights to favor reasoning paths that lead to proven correct solutions.

---

## 1. Master Configuration (`config/yaml/rl/rl.yaml`)

```yaml
output_dir: runs/rl
checkpoint_dir: checkpoints/rl

data:
  train_path: output/rl/train_problems.jsonl
  val_path: output/rl/val_problems.jsonl
  test_path: output/rl/test_problems.jsonl
  transfer_path: data/rl/transfer_problems.jsonl

model:
  checkpoint: checkpoints/sft/best_checkpoint_medium.pt
  reference_checkpoint: checkpoints/sft/best_checkpoint_medium.pt
  tokenizer_dir: models/v3/tokenizer
  context_length: 2048

training:
  seed: 42
  max_steps: 300
  batch_size: 1
  gradient_accumulation_steps: 1
  learning_rate: 1.0e-6
  max_grad_norm: 1.0
  mixed_precision: bf16
  update_mode: online
  log_interval: 1
  save_interval: 50
  save_best: true

rl:
  algorithm: grpo              # Group Relative Policy Optimization (Critic-Free)
  group_size: 4                # G = 4 candidate rollouts per problem
  clip_range: 0.2              # PPO-style surrogate clipping boundary
  kl_weight: 0.04              # KL divergence penalty vs. frozen reference model
  entropy_coef: 0.001
  train_reasoning: true
  train_solution: true

reward:
  mode: partial
  success_reward: 1.0
  failure_reward: 0.0
  timeout_penalty: -0.2
  runtime_error_penalty: -0.1

reasoning:
  enabled: true
  max_tokens: 512

generation:
  temperature: 0.7
  top_p: 0.95
  max_new_tokens: 512
```

---

## 2. Launching Training

### Step 1: Compile the 4-Pillar Problem Dataset
```bash
PYTHONPATH=. python3 cli/rl/data/build_rl_dataset.py --config config/yaml/rl/rl_data.yaml
```

### Step 2: Launch GRPO Training
```bash
# Standard single-node training:
PYTHONPATH=. python3 cli/rl/train/train_verifiable_rl.py --config config/yaml/rl/rl.yaml

# Distributed multi-GPU training with torchrun:
torchrun --standalone --nproc_per_node=gpu cli/rl/train/train_verifiable_rl.py --config config/yaml/rl/rl.yaml

# Fast smoke test / dry run (3 verification steps):
PYTHONPATH=. python3 cli/rl/train/train_verifiable_rl.py --config config/yaml/rl/rl.yaml --dry_run
```

---

## 3. Checkpointing & Model Artifacts

During training, checkpoints are saved automatically to `checkpoints/rl/`:
- `latest.pt`: Most recent checkpoint state.
- `best.pt`: Checkpoint with highest validation reward / pass rate.
- `final.pt`: Final model weights produced upon training completion.
- `checkpoint_step_<N>.pt`: Periodic snapshots at every `save_interval`.

Each checkpoint preserves:
1. `model_state_dict` (neural network parameters)
2. `model_config` (model architecture)
3. `optimizer_state_dict` & `scheduler_state_dict`
4. `curriculum_state` (current problem level and accuracy stats)
5. `rng_state` (exact seed state for bit-for-bit resumption)
