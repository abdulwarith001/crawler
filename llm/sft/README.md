# Supervised Fine-Tuning & Long-CoT Reasoning (`llm/sft`)

The **SFT Subsystem** manages supervised conversation formatting, prompt masking, and **Long-Chain-of-Thought (Long-CoT)** reasoning trace generation.

---

## 1. Long-CoT Reasoning Protocol

To instill deliberate algorithmic thinking into base models, we use a structured `<think>...</think>` delimiter protocol:

```text
User: Write a function to check if a binary tree is symmetric.

Assistant:
<think>
1. A binary tree is symmetric if the left subtree is a mirror reflection of the right subtree.
2. Two trees t1 and t2 are mirrors if:
   - Both are None -> True
   - Exactly one is None -> False
   - t1.val == t2.val
   - is_mirror(t1.left, t2.right) and is_mirror(t1.right, t2.left)
3. Let's implement the helper recursively.
</think>

```python
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def is_symmetric(root: TreeNode | None) -> bool:
    if not root:
        return True
    def is_mirror(t1: TreeNode | None, t2: TreeNode | None) -> bool:
        if not t1 and not t2:
            return True
        if not t1 or not t2:
            return False
        return t1.val == t2.val and is_mirror(t1.left, t2.right) and is_mirror(t1.right, t2.left)
    return is_mirror(root.left, root.right)
```<eos>
```

---

## 2. API Reference (`SFTFormatter`)

```python
from llm.sft.train.formatting import SFTFormatter

# 1. Format Long-CoT response
response_text = SFTFormatter.format_reasoning_message(
    thought="Step 1: Check edge cases...",
    answer="```python\ndef foo(): pass\n```"
)

# 2. Parse model completion into thought chain and final answer
thought, answer = SFTFormatter.parse_reasoning_response(response_text)

# 3. Extract executable code snippets from markdown fences
code_snippets = SFTFormatter.extract_code_blocks(answer, language="python")
```
