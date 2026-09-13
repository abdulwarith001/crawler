# 🔬 Stage 3 DPO Evaluation Platform Guide

The **DPO Evaluation Platform** evaluates the preference alignment, win-rate, reward margin separation, and drift of the fine-tuned Policy Model against the base SFT Reference Model on unseen test data.

---

## 📊 1. Core Evaluation Metrics

| Metric | Target | Description |
| :--- | :---: | :--- |
| **`eval_accuracy`** | `> 85.0%` | Percentage of test pairs where policy ranks chosen higher than rejected. |
| **`eval_reward_margin`** | `> +1.50` | Average reward separation $\hat{r}(y_w) - \hat{r}(y_l)$. |
| **`eval_dpo_loss`** | `< 0.30` | Bradley-Terry loss on held-out test pairs. |
| **`chosen_logprob_drift`** | Monitored | Policy probability shift on chosen responses from reference model. |
| **`approx_kl`** | `< 0.20` | Quadratic KL divergence approximation telemetry. |

---

## ⚙️ 2. Configuration Reference (`config/yaml/dpo/dpo_eval.yaml`)

```yaml
policy_checkpoint: "checkpoints/dpo/best_checkpoint_medium_dpo.pt"
reference_checkpoint: "checkpoints/sft/best_checkpoint_medium.pt"
tokenizer_dir: "models/v3/tokenizer"

eval_dataset: "output/dpo/val.jsonl"
context_length: 4096
batch_size: 4
beta: 0.1

output_dir: "output/dpo/evaluations"
```

---

## 🚀 3. CLI Execution

```bash
# Run full evaluation benchmark:
PYTHONPATH=. python3 cli/dpo/eval.py --config config/yaml/dpo/dpo_eval.yaml

# Override checkpoints via CLI:
PYTHONPATH=. python3 cli/dpo/eval.py \
  --policy_checkpoint checkpoints/dpo/best_checkpoint_medium_dpo.pt \
  --reference_checkpoint checkpoints/sft/best_checkpoint_medium.pt \
  --eval_dataset output/dpo/val.jsonl
```

---

## 📋 4. Benchmark Summary Output (`benchmark_results.json`)

```json
{
  "eval_dpo_loss": 0.2415,
  "eval_accuracy": 0.9120,
  "eval_reward_margin": 1.8420,
  "eval_chosen_reward": 0.9210,
  "eval_rejected_reward": -0.9210
}
```
