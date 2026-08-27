# Stage 4: Verifiable RL Problem Data Platform

## 1. Problem Datasets Overview

Problems are formatted as JSON Lines (`.jsonl`) files in `data/rl/`:
- `data/rl/train_problems.jsonl`: Online policy gradient training problems.
- `data/rl/val_problems.jsonl`: Validation problems for tracking generalization and saving `best.pt`.
- `data/rl/test_problems.jsonl`: Held-out benchmark for post-training evaluation.
- `data/rl/transfer_problems.jsonl`: Cross-problem paired transfer evaluation.

---

## 2. Problem Schema & Domain Contracts

### Mathematics
```json
{
  "id": "math_001",
  "domain": "mathematics",
  "level": 1,
  "prompt": "Evaluate 18 * 12 + 64 / 8.",
  "metadata": {
    "ground_truth": "224"
  },
  "verifier_config": {
    "mode": "numeric"
  }
}
```
* **Verifier**: Evaluates numerical expressions, fractions, or symbolic equations with SymPy (`"mode": "numeric"` or `"mode": "symbolic"`).

---

### Coding
```json
{
  "id": "code_001",
  "domain": "coding",
  "level": 1,
  "prompt": "Write a Python function `is_even(n: int) -> bool` returning True if n is even, False otherwise.",
  "metadata": {
    "language": "python",
    "entry_point": "is_even",
    "tests": [
      {"input": [4], "output": true},
      {"input": [7], "output": false}
    ]
  },
  "verifier_config": {}
}
```
* **Verifier**: Executes inside a secure subprocess sandbox with memory/CPU limits and tests the `entry_point`. Feedback describes test failures without leaking solutions.

---

### Algorithms
```json
{
  "id": "algo_001",
  "domain": "algorithms",
  "level": 2,
  "prompt": "Write a Python function `two_sum(nums: list, target: int) -> list` that returns indices of two numbers adding to target.",
  "metadata": {
    "entry_point": "two_sum",
    "hidden_tests": [
      {"input": [[2, 7, 11, 15], 9], "output": [0, 1]},
      {"input": [[3, 2, 4], 6], "output": [1, 2]}
    ]
  },
  "verifier_config": {
    "success_bonus": 0.0
  }
}
```
* **Verifier**: Evaluates multiple hidden test batches and computes a partial score fraction ($\text{passed} / \text{total}$) plus optional full-pass bonus.
