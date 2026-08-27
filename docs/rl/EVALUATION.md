# Stage 4: Scientific Evaluation & Ablations

## 1. Held-Out Evaluation

To evaluate your Stage 4 trained model against the baseline (e.g. SFT or DPO) on unseen benchmark problems:

```bash
python3 -m cli.rl.evaluate.evaluate_verifiable_rl \
    --checkpoint checkpoints/rl/best.pt \
    --baseline_checkpoint checkpoints/dpo/final.pt \
    --dataset_path data/rl/test_problems.jsonl
```

### Metrics Output:
- **Pass@1 Accuracy**: Percentage of problems solved on the very first attempt.
- **Eventual Pass Rate**: Percentage of problems solved within maximum allowed attempts.
- **Average Attempts**: Average number of attempts per problem (measure of trial efficiency).
- **Domain Accuracy**: Breakdown across Mathematics, Coding, and Algorithms.
- **Learning Efficiency**: $\Delta \text{Accuracy} / \text{Training Tokens Processed}$.

Reports are automatically generated and saved to:
- `evaluations/rl/report.md`
- `evaluations/rl/report.json`

---

## 2. Interactive Problem Inspection

To visually inspect how the model reasons, submits solutions, receives verifier feedback, and retries in real-time:

```bash
# Evaluate a single problem or batch
python3 -m cli.rl.tools.run_problem \
    --problem data/rl/test_problems.jsonl \
    --max_attempts 3
```

---

## 3. Automated Ablation Studies

To test the specific contribution of individual system components:

```bash
python3 -m cli.rl.experiments.run_ablation \
    --config config/yaml/verifiable_rl.yaml
```

### Ablation Suite:
| Experiment | Overrides | Scientific Question |
| :--- | :--- | :--- |
| `full_vrrl` | Default configuration | Baseline performance of full VRRL |
| `no_reasoning` | `train_reasoning: false` | Is explicit chain-of-thought reinforced more effectively than direct solutions? |
| `no_retry` | `max_attempts: 1` | Does iterative retry with feedback improve final accuracy? |
| `no_kl` | `kl_weight: 0.0` | Does policy drift occur when reference model KL is disabled? |
| `no_retention` | `lm_weight: 0.0` | Does language model retention prevent catastrophic forgetting? |
| `binary_reward` | `mode: binary` | Do partial scores train better than binary 0/1 rewards? |
