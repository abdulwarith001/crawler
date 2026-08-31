# Reinforcement Learning & Verifiable Reasoning (`llm/rl`)

The **RL Subsystem** implements Reinforcement Learning with Verifiable Rewards (RLVR / DeepSeek-R1 style), featuring **Group Relative Policy Optimization (GRPO)** and **Sandboxed Code Execution Verifiers** for autonomous coding and debugging.

---

## 1. Group Relative Policy Optimization (GRPO)

GRPO eliminates the need for an external Critic/Value neural network by standardizing relative rewards across a group of $G$ sampled outputs for each problem prompt:

$$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

### Clipped Surrogate Objective:
$$\mathcal{L}_{\text{GRPO}}(\theta) = - \frac{1}{G} \sum_{i=1}^G \min\left( \frac{\pi_\theta(o_i|q)}{\pi_{\text{old}}(o_i|q)} A_i, \text{clip}\left(\frac{\pi_\theta}{\pi_{\text{old}}}, 1-\epsilon, 1+\epsilon\right) A_i \right) + \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$

* **50% Memory Savings**: No separate Value model required.
* **Stable Updates**: Relies on true deterministic ground-truth verification rather than learned reward approximations.

---

## 2. Sandboxed Code Verifier (`CodingVerifier`)

Executes candidate Python code solutions inside an isolated subprocess against unit test assertions with strict timeouts and memory boundaries:

```python
from llm.rl.verifiers.coding import CodingVerifier
from llm.rl.problems.base import Problem

verifier = CodingVerifier(timeout_seconds=2.0)

problem = Problem(
    id="two_sum",
    domain="coding",
    prompt="Write two_sum(nums, target) returning indices.",
    verifier_config={"test_code": "assert two_sum([2, 7, 11, 15], 9) == [0, 1]"}
)

result = verifier.verify(problem, model_response)
print(result.passed, result.reward)
```

### Verifiable Reward Rubric:
* **`+1.0`**: Code compiles, runs, and passes all unit tests within the timeout limit.
* **`+0.1`**: Formatting bonus for structured reasoning inside `<think>...</think>`.
* **`0.0`**: Syntax errors, assertion failures, infinite loops, or memory quota exceeded.
