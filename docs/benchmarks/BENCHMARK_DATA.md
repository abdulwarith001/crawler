# 📦 Benchmark Data Platform & Datasets Reference

This document details the acquisition, schemas, splits, and offline caching platform for all official academic and industry evaluation benchmarks evaluated by the Nylon V1 platform.

---

## ⚙️ Configuration File: `config/yaml/benchmark/benchmark_data.yaml`

Dataset downloads and cache paths are managed centrally via [`config/yaml/benchmark/benchmark_data.yaml`](file:///Users/engmare/personal-projects/crawler/config/yaml/benchmark/benchmark_data.yaml).

### Running Dataset Ingestion:
```bash
# Download and cache all enabled benchmarks:
python3 -m cli.benchmark.fetch_benchmarks --config config/yaml/benchmark/benchmark_data.yaml --all

# Download only specific benchmarks:
python3 -m cli.benchmark.fetch_benchmarks --config config/yaml/benchmark/benchmark_data.yaml --benchmark humaneval
python3 -m cli.benchmark.fetch_benchmarks --config config/yaml/benchmark/benchmark_data.yaml --benchmark gsm8k
```

All datasets are saved into `output/benchmarks/<benchmark_name>/` (with fallback lookup in `evaluations/benchmarks/`).

---

## 📚 Supported Benchmark Datasets

### 1. OpenAI HumanEval (Python Code Generation)
* **Official Source**: `https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz`
* **Format**: Gzip compressed JSONL
* **Sample Count**: 164 hand-crafted Python programming problems.
* **Target Split**: `validation.jsonl` (first 50) and `test.jsonl` (all 164).
* **Schema**:
```json
{
  "task_id": "HumanEval/0",
  "prompt": "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n    >>> has_close_elements([1.0, 2.8, 3.0], 0.3)\n    True\n    \"\"\"\n",
  "entry_point": "has_close_elements",
  "canonical_solution": "    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n                distance = abs(elem - elem2)\n                if distance < threshold:\n                    return True\n    return False\n",
  "test": "METADATA = {}\n\ndef check(candidate):\n    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True\n    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False\n"
}
```

---

### 2. Google MBPP (Mostly Basic Python Problems)
* **Official Source**: `https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl`
* **Sample Count**: 974 crowd-sourced Python programming challenges.
* **Evaluation Standard**: Unit test assertion harness measuring functional correctness.
* **Schema**:
```json
{
  "task_id": 1,
  "text": "Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].",
  "code": "R = 3\nC = 3\ndef min_cost(cost, m, n):\n ...",
  "test_list": [
    "assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8"
  ]
}
```

---

### 3. OpenAI GSM8K (Grade School Math)
* **Official Source**: `https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl`
* **Sample Count**: 1,319 test problems.
* **Evaluation Standard**: Multi-step arithmetic reasoning terminating with `#### <exact_numeric_answer>`.
* **Schema**:
```json
{
  "question": "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
  "answer": "Janet sells 16 - 3 - 4 = 9 duck eggs a day.\nShe makes 9 * 2 = $18 every day at the farmer’s market.\n#### 18"
}
```

---

### 4. MMLU (Massive Multitask Language Understanding)
* **HuggingFace Dataset**: `cais/mmlu`
* **Subjects Evaluated (14 Core STEM & Humanities)**:
  * `college_computer_science`, `machine_learning`, `formal_logic`
  * `college_mathematics`, `abstract_algebra`, `elementary_mathematics`
  * `high_school_physics`, `high_school_chemistry`, `high_school_biology`, `conceptual_physics`
  * `philosophy`, `world_religions`, `econometrics`, `sociology`
* **Schema**:
```json
{
  "question": "What is the computational complexity of Dijkstra's algorithm implemented with a binary heap?",
  "choices": ["O(V^2)", "O((V + E) log V)", "O(V log E)", "O(E^2)"],
  "answer": 1
}
```

---

### 5. AI2 ARC (Abstraction and Reasoning Corpus - Challenge)
* **HuggingFace Dataset**: `allenai/ai2_arc` (`ARC-Challenge`)
* **Focus**: Difficult grade-school multiple-choice science questions requiring complex reasoning.
* **Schema**:
```json
{
  "id": "Mercury_SC_401180",
  "question": "Which statement best explains why photosynthesis is the foundation of most food webs?",
  "choices": {
    "text": ["Sunlight is the primary source of energy for ecosystems.", "Carbon dioxide is consumed by herbivores.", "Water is converted to chemical energy by consumers.", "Decomposers rely directly on sunlight."],
    "label": ["A", "B", "C", "D"]
  },
  "answerKey": "A"
}
```

---

### 6. HellaSwag & OpenBookQA
* **HellaSwag (`Rowan/hellaswag`)**: Common sense reasoning predicting natural continuations of everyday scenarios.
* **OpenBookQA (`allenai/openbookqa`)**: 4-choice questions requiring association of an open-book science fact with real-world knowledge.

---

## 🔒 Split Protection & Anti-Contamination Rules

1. **Strict Split Isolation**:
   * Pretraining corpora (`data/shards/stage1` & `data/shards/stage2`) are filtered against the prompt hashes and token shingles of these evaluation sets.
2. **Contamination Auditing**:
   * During evaluation, `cli.benchmark.run --suite contamination` runs a 13-gram shingle overlap audit between pretraining training data and the benchmark prompts to ensure zero memorization.
