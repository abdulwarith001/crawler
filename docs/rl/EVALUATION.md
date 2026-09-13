# Stage 4: Scientific Evaluation & Ablations

## 1. Held-Out Evaluation

To evaluate your Stage 4 GRPO trained model against the Stage 2 SFT baseline on the held-out benchmark problems:

```bash
# Using YAML configuration:
python3 -m cli.rl.eval --config config/yaml/rl/rl_eval.yaml

# Quick smoke evaluation:
python3 -m cli.rl.eval --dry_run

# Custom cap or target:
python3 -m cli.rl.eval --config config/yaml/rl/rl_eval.yaml --limit 10
```

### Metrics Output:
- **Pass@1 Accuracy**: Percentage of problems solved on the very first attempt.
- **Eventual Pass Rate**: Percentage of problems solved within maximum allowed attempts.
- **Average Attempts**: Average number of attempts per problem (measure of trial efficiency).
- **4-Pillar Domain Accuracy**: Detailed breakdown across:
  1. **Tools** (Function call schema validity, argument accuracy, parallel calls, hard negatives)
  2. **Constraints** (Negative constraints, exact bullet counts, word limits, strict JSON formatting)
  3. **Coding** (Python function pass rates on MBPP hidden unit tests)
  4. **Mathematics** (Exact numeric ground-truth accuracy on GSM8K)
- **Learning Efficiency**: $\Delta \text{Accuracy} / \text{Training Tokens Processed}$.

Reports are automatically generated and saved to:
- `evaluations/rl/report.md`
- `evaluations/rl/report.json`

---

## 2. Interactive Problem Inspection

To visually inspect how the model reasons, submits solutions, receives verifier feedback, and retries in real-time:

```bash
# Evaluate a single problem or batch interactively:
python3 -m cli.rl.tools.run_problem \
    --problem output/rl/test_problems.jsonl \
    --max_attempts 3
```

---

## 3. Automated Ablation Studies

To evaluate the specific contribution of individual system components (GRPO vs. PPO, with/without reasoning, with/without KL penalty):

```bash
python3 -m cli.rl.experiments.run_ablation \
    --config config/yaml/rl/rl.yaml
```

### Ablation Suite:
| Experiment | Overrides | Scientific Question |
| :--- | :--- | :--- |
| `full_vrrl` | Default configuration (`grpo`, $G=4$, reasoning enabled) | Baseline performance of full VRRL with GRPO |
| `no_reasoning` | `train_reasoning: false` | Is explicit chain-of-thought reinforced more effectively than direct solutions? |
| `no_retry` | `max_attempts: 1` | Does iterative retry with feedback improve final accuracy? |
| `no_kl` | `kl_weight: 0.0` | Does policy drift occur when reference model KL is disabled? |
| `binary_reward` | `mode: binary` | Do partial scores train better than binary 0/1 rewards? |
