# Stage 4: Verifiable Reasoning Reinforcement Learning (VRRL)

## 1. Overview
Stage 4 is a post-training reinforcement learning stage that takes an existing model checkpoint (Base, SFT, or DPO) and trains it through **verifiable problem-solving experience**.

The model reasons through problems, attempts solutions, receives objective feedback from deterministic verifiers (unit tests, numerical and symbolic algebra engines), retries when wrong, and updates its parameters from those trajectories.

```
                      1. Sample Problem (Math / Code / Algo)
                                  │
                                  ▼
                      2. Generate Reasoning & Solution
                         <reasoning> ... </reasoning>
                         <solution>  ... </solution>
                                  │
                                  ▼
                      3. Objective Deterministic Verifier
                         (Isolated sandbox unit tests / SymPy)
                                  │
                  ┌───────────────┴──────────────┐
                  ▼                              ▼
             [PASSED]                         [FAILED]
                  │                              │
                  │                   4. Inject Feedback & Retry
                  │                      (Attempt 2..N)
                  │                              │
                  └───────────────┬──────────────┘
                                  ▼
                      5. Collect Full Trajectory
                         (Tokens, Action Masks, Rewards)
                                  │
                                  ▼
                      6. Compute VRRL Loss & Update
                         (Policy θ → θ', Reference Model Frozen)
```

---

## 2. Directory Layout

Following the repository's convention:
- **`src/`**: Strictly TypeScript crawler code.
- **`llm/rl/`**: Stage 4 Python implementation modules.
- **`checkpoints/rl/`**: Saved model checkpoints (`latest.pt`, `best.pt`, `final.pt`).
- **`runs/rl/`**: Run logs, trajectories, and manifest files (`metrics.jsonl`, `episodes.jsonl`, `manifest.json`).
- **`data/rl/`**: Curated problem banks (`train`, `val`, `test`, `transfer`).
- **`docs/rl/`**: Architectural documentation and guides.
- **`cli/rl/`**: Executable CLI tools.

---

## 3. Quickstart Commands

```bash
# 1. Compile 4-pillar verifiable dataset (Tools, Constraints, Coding, Math)
PYTHONPATH=. python3 cli/rl/data/build_rl_dataset.py --config config/yaml/rl/rl_data.yaml

# 2. Test a single problem interactively
python3 -m cli.rl.tools.run_problem --problem output/rl/test_problems.jsonl --max_attempts 3

# 3. Run Stage 4 RL training (GRPO)
python3 -m cli.rl.train.train_verifiable_rl --config config/yaml/rl/rl.yaml

# 4. Evaluate checkpoint against baseline on held-out tests
python3 -m cli.rl.evaluate.evaluate_verifiable_rl \
    --checkpoint checkpoints/rl/best.pt \
    --baseline_checkpoint checkpoints/sft/best_checkpoint_medium.pt \
    --dataset_path output/rl/test_problems.jsonl

# 5. Run automated ablation experiments
python3 -m cli.rl.experiments.run_ablation --config config/yaml/rl/rl.yaml
```

