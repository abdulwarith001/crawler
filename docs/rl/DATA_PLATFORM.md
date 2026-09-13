# Stage 4: Verifiable RL Problem Data Platform (4-Pillar Architecture)

The Stage 4 Data Platform compiles a unified, balanced problem dataset designed specifically for **Reinforcement Learning with Verifiable Rewards (RLVR)** and **Group Relative Policy Optimization (GRPO)**.

Every problem is paired with a **deterministic automated verifier** (unit tests, math equality, tool call schemas, or structural constraint validators) rather than a subjective human preference model.

---

## 1. The 4-Pillar Mixture Distribution

Configured in [config/yaml/rl/rl_data.yaml](file:///Users/engmare/personal-projects/crawler/config/yaml/rl/rl_data.yaml):

| Pillar | Weight | Sourcing & Characteristics | Capabilities Evaluated |
| :--- | :---: | :--- | :--- |
| **1. Tools** | **35%** | `output/custom_tools/anneal.jsonl` | Function argument schema validation, parallel tool calling, sequential chaining, hard negatives (prohibiting tools when unneeded). |
| **2. Constraints** | **25%** | Google Research IFEval (Instruction-Following Evaluation) | Negative constraints ("never use X", forbidden punctuation), exact bullet counts, word limits, and strict JSON schemas. |
| **3. Coding** | **20%** | Google Research MBPP (Mostly Basic Python Problems) | Real Python function synthesis evaluated in isolated sandbox with hidden `assert` unit tests. |
| **4. Mathematics** | **20%** | OpenAI GSM8K (Grade School Math) | Multi-step word problems, arithmetic reasoning, and deterministic numerical ground truths. |

---

## 2. Compilation & Generation CLI

Compile the dataset into training, validation, and held-out test splits with a single command:

```bash
# Compile target 1,000 problems (Default: 85% Train, 10% Val, 5% Test)
PYTHONPATH=. python3 cli/rl/data/build_rl_dataset.py --config config/yaml/rl/rl_data.yaml

# Custom target scale (e.g. 5,000 problems)
PYTHONPATH=. python3 cli/rl/data/build_rl_dataset.py --config config/yaml/rl/rl_data.yaml --target 5000 --output_dir output/rl
```

### Generated Files in `output/rl/`:
- `output/rl/train_problems.jsonl`: Primary problem bank for online GRPO rollouts.
- `output/rl/val_problems.jsonl`: Validation problems for tracking generalization and saving `best.pt`.
- `output/rl/test_problems.jsonl`: Held-out benchmark for scientific post-training evaluation.

---

## 3. Problem Schema & Domain Contracts

All problems in the `.jsonl` files share the unified `Problem` schema:

```json
{
  "id": "rl_unique_id",
  "domain": "tools | constraints | coding | mathematics",
  "level": 1,
  "prompt": "User prompt text...",
  "metadata": {},
  "verifier_config": {}
}
```

### Pillar 1: Tools (`domain: "tools"`)
```json
{
  "id": "rl_tool_142",
  "domain": "tools",
  "level": 2,
  "prompt": "Look up the current stock price of NVDA and AAPL.",
  "metadata": {
    "scenario_type": "parallel_calls"
  },
  "verifier_config": {
    "call_policy": "required",
    "scenario_type": "parallel_calls",
    "available_tools": [
      {
        "name": "get_stock_price",
        "description": "Fetch real-time ticker price",
        "parameters": {"ticker": {"type": "string", "required": true}}
      }
    ],
    "expected_calls": [
      {"name": "get_stock_price", "arguments": {"ticker": "NVDA"}},
      {"name": "get_stock_price", "arguments": {"ticker": "AAPL"}}
    ]
  }
}
```
* **Verifier**: [llm/rl/verifiers/tools.py](file:///Users/engmare/personal-projects/crawler/llm/rl/verifiers/tools.py)
* **Rules**: Parses model output for `<tool_call>{"name": ..., "arguments": ...}</tool_call>`. Validates exact argument values, checks parallel call completeness, and enforces `call_policy: "prohibited"` on hard negative prompts.

---

### Pillar 2: Constraints (`domain: "constraints"`)
```json
{
  "id": "rl_cstr_089",
  "domain": "constraints",
  "level": 2,
  "prompt": "Explain photosynthesis in exactly 3 bullet points. Do not use the word 'plant'.",
  "metadata": {
    "category": "forbidden_terms"
  },
  "verifier_config": {
    "negative_constraints": ["plant", "plants"],
    "exact_bullet_points": 3,
    "max_words": 100
  }
}
```
* **Verifier**: [llm/rl/verifiers/constraints.py](file:///Users/engmare/personal-projects/crawler/llm/rl/verifiers/constraints.py)
* **Rules**: Deterministically validates that forbidden terms never appear (case-insensitive boundary matching), counts bullet items, checks word limits, or parses strict JSON syntax.

---

### Pillar 3: Coding (`domain: "coding"`)
```json
{
  "id": "rl_code_mbpp_24",
  "domain": "coding",
  "level": 2,
  "prompt": "Write a Python function `binary_search(arr, target)` that returns the index of target or -1.",
  "metadata": {
    "source": "mbpp"
  },
  "verifier_config": {
    "entry_point": "binary_search",
    "test_code": "assert binary_search([1,2,3,4,5], 3) == 2\nassert binary_search([1,2,4,5], 3) == -1",
    "timeout_seconds": 2.0
  }
}
```
* **Verifier**: [llm/rl/verifiers/coding.py](file:///Users/engmare/personal-projects/crawler/llm/rl/verifiers/coding.py) & [sandbox.py](file:///Users/engmare/personal-projects/crawler/llm/rl/verifiers/sandbox.py)
* **Rules**: Injects candidate code into an isolated sandbox subprocess. Executes unit test assertions within a 2-second timeout and 512 MB memory boundary.

---

### Pillar 4: Mathematics (`domain: "mathematics"`)
```json
{
  "id": "rl_math_gsm8k_304",
  "domain": "mathematics",
  "level": 1,
  "prompt": "Janet’s ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. How many eggs are left?",
  "metadata": {
    "ground_truth": "9"
  },
  "verifier_config": {
    "mode": "numeric"
  }
}
```
* **Verifier**: [llm/rl/verifiers/math.py](file:///Users/engmare/personal-projects/crawler/llm/rl/verifiers/math.py)
* **Rules**: Extracts the model's final answer from `<answer>...</answer>` or `\boxed{...}` and compares numeric / algebraic equivalence with SymPy.
