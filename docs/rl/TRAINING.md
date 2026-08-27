# Stage 4: VRRL Training Guide

## 1. Configuration

The training stage is configured via `config/yaml/verifiable_rl.yaml`:

```yaml
output_dir: runs/rl
checkpoint_dir: checkpoints/rl

data:
  train_path: data/rl/train_problems.jsonl
  val_path: data/rl/val_problems.jsonl
  test_path: data/rl/test_problems.jsonl
  transfer_path: data/rl/transfer_problems.jsonl

model:
  checkpoint: checkpoints/dpo/final.pt
  reference_checkpoint: checkpoints/dpo/final.pt
  tokenizer_dir: models/tokenizer
  context_length: 2048

training:
  seed: 42
  max_steps: 100
  batch_size: 1
  learning_rate: 1.0e-6
  update_mode: online          # "online" (N=1) or "batch"
  save_interval: 50
  save_best: true

rl:
  algorithm: reinforce         # "reinforce" or "ppo"
  train_reasoning: true
  train_solution: true
  entropy_coef: 0.01

attempts:
  max_attempts: 3
  feedback_enabled: true

retention:
  enabled: true
  lm_weight: 0.05
  kl_weight: 0.02

curriculum:
  enabled: true
  strategy: adaptive           # Automatically unlocks Levels 1 -> 2 -> 3
  success_threshold: 0.75
```

---

## 2. Launching Training

```bash
# Full training run
python3 -m cli.rl.train.train_verifiable_rl --config config/yaml/verifiable_rl.yaml

# Quick dry run (5 seconds)
python3 -m cli.rl.train.train_verifiable_rl --config config/yaml/verifiable_rl.yaml --dry_run

# Override hyper-parameters via CLI flags
python3 -m cli.rl.train.train_verifiable_rl \
    --config config/yaml/verifiable_rl.yaml \
    --learning_rate 5e-7 \
    --max_steps 200 \
    --algorithm reinforce
```

---

## 3. Checkpointing Behavior

During training, checkpoints are saved automatically to `checkpoints/rl/`:
- `latest.pt`: Most recent checkpoint state.
- `best.pt`: Checkpoint with highest reward / pass rate.
- `final.pt`: Produced upon training completion.
- `checkpoint_step_<N>.pt`: Periodic snapshots at every `save_interval`.

Each checkpoint preserves:
1. `model_state_dict` (neural network weights)
2. `model_config` (model architecture)
3. `optimizer_state_dict` & `scheduler_state_dict`
4. `curriculum_state` (current level and success statistics)
5. `rng_state` (exact seed state for bit-for-bit resumption)
