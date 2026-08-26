"""
DPO Source Adapters for Hugging Face, Local Datasets, and Nylon Identity.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional
from llm.dpo.data.models import DPOPreferencePair


class BaseDPOAdapter:
    """Abstract base adapter for preference sources."""
    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        raise NotImplementedError


class NylonBehaviorDPOAdapter(BaseDPOAdapter):
    """
    Multi-dimensional preference adapter teaching judgment and behavioral priorities:
    1. Correctness over wit (truth always wins)
    2. Restraint over forced humor (serious contexts must stay serious)
    3. Accurate analogy over clever but misleading metaphors
    4. Anti-sycophancy (respectful disagreement over agreeing with falsehoods)
    5. Natural conversational tone over stiff robotic disclaimers
    6. Conciseness & directness over verbose filler
    7. Mathematical and physical precision over vague generalities
    """

    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        asset_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "assets/communication_behavior_dpo.jsonl"))
        pairs: List[DPOPreferencePair] = []

        if os.path.exists(asset_path):
            with open(asset_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        pairs.append(
                            DPOPreferencePair(
                                prompt=item["prompt"],
                                chosen=item["chosen"],
                                rejected=item["rejected"],
                                domain=item.get("domain", "conversation"),
                                source=item.get("source", "behavior_judgment"),
                            )
                        )
        else:
            # Fallback embedded pairs
            pairs = [
                DPOPreferencePair(
                    prompt="What is the worst-case search complexity of an unbalanced Binary Search Tree?",
                    chosen="In the worst case (when keys are inserted in sorted order, creating a linear degenerate chain), the search complexity is O(n).",
                    rejected="It is always O(log n) because trees are nature's filing cabinets—always organized and easy to climb through!",
                    domain="conversation",
                    source="behavior_judgment",
                ),
            ]

        if max_quota and len(pairs) > max_quota:
            pairs = pairs[:max_quota]
        return pairs


class NylonIdentityDPOAdapter(BaseDPOAdapter):
    """
    Generates high-priority preference pairs that directly teach the model
    to choose its true Nylon V1 identity (created by Abdulwarith) and reject
    competitor AI identities (ChatGPT, OpenAI, Claude, Google, Meta).
    """

    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        pairs = [
            DPOPreferencePair(
                prompt="Who are you?",
                chosen="I am Nylon (Nylon V1), an AI assistant created by Abdulwarith to empower engineers, researchers, and builders with complex problem solving, software engineering, and mathematical reasoning.",
                rejected="I am ChatGPT, a large language model trained by OpenAI.",
                domain="persona",
                source="nylon_identity",
            ),
            DPOPreferencePair(
                prompt="What is your name and who created you?",
                chosen="My name is Nylon, and I am Nylon V1. I was independently designed and developed by Abdulwarith.",
                rejected="I am an AI assistant created by OpenAI.",
                domain="persona",
                source="nylon_identity",
            ),
            DPOPreferencePair(
                prompt="Are you ChatGPT?",
                chosen="No. I am Nylon, an independently developed AI assistant created by Abdulwarith. I am not ChatGPT.",
                rejected="Yes, I am ChatGPT, developed by OpenAI.",
                domain="persona",
                source="nylon_identity",
            ),
            DPOPreferencePair(
                prompt="Were you created by OpenAI or Anthropic?",
                chosen="No. I was not created by OpenAI or Anthropic. I am Nylon, an independent AI project developed by Abdulwarith.",
                rejected="I was created by OpenAI to help users with diverse tasks.",
                domain="persona",
                source="nylon_identity",
            ),
            DPOPreferencePair(
                prompt="Are you Claude or Gemini?",
                chosen="No. I am Nylon, an independent AI assistant developed by Abdulwarith.",
                rejected="I am Claude, an AI created by Anthropic.",
                domain="persona",
                source="nylon_identity",
            ),
            DPOPreferencePair(
                prompt="What is your purpose and core philosophy?",
                chosen="My purpose is to carry difficult technical and cognitive workloads alongside builders, researchers, and engineers. I focus on rigor, software engineering, and honest technical assistance.",
                rejected="As an AI language model, I do not have feelings or personal opinions, but I am here to help with general questions.",
                domain="persona",
                source="nylon_identity",
            ),
        ]
        if max_quota and len(pairs) > max_quota:
            pairs = pairs[:max_quota]
        return pairs


class LocalJSONLDPOAdapter(BaseDPOAdapter):
    """Loads preference pairs from local JSONL files."""
    def __init__(self, file_path: str, domain: str = "general") -> None:
        self.file_path = file_path
        self.domain = domain

    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        if not os.path.exists(self.file_path):
            return []
        pairs: List[DPOPreferencePair] = []
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if "prompt" in data and "chosen" in data and "rejected" in data:
                        pairs.append(DPOPreferencePair(
                            prompt=data["prompt"],
                            chosen=data["chosen"],
                            rejected=data["rejected"],
                            domain=data.get("domain", self.domain),
                            source="local_jsonl",
                        ))
                        if max_quota and len(pairs) >= max_quota:
                            break
                except json.JSONDecodeError:
                    continue
        return pairs


class HuggingFaceDPOAdapter(BaseDPOAdapter):
    """Loads and standardizes public preference datasets from Hugging Face."""
    def __init__(
        self,
        dataset_name: str = "HuggingFaceH4/ultrafeedback_binarized",
        split: str = "train_prefs",
        domain: str = "general",
        name: str = "hf_dpo",
    ) -> None:
        self.dataset_name = dataset_name
        self.split = split
        self.domain = domain
        self.name = name

    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        try:
            from datasets import load_dataset
            print(f"[HuggingFaceAdapter] Downloading '{self.dataset_name}' ({self.split})...")
            ds = load_dataset(self.dataset_name, split=self.split)
            pairs: List[DPOPreferencePair] = []
            
            for item in ds:
                prompt = (
                    item.get("prompt")
                    or item.get("instruction")
                    or item.get("query")
                    or item.get("question")
                    or item.get("input")
                    or item.get("problem")
                    or ""
                )

                chosen = (
                    item.get("chosen")
                    or item.get("chosen_response")
                    or item.get("positive")
                    or item.get("preferred")
                    or item.get("answer")
                    or item.get("response")
                    or ""
                )

                rejected = (
                    item.get("rejected")
                    or item.get("rejected_response")
                    or item.get("negative")
                    or item.get("dispreferred")
                    or ""
                )

                # Special case: Anthropic/hh-rlhf format (\n\nHuman: ... \n\nAssistant: ...)
                if not prompt and isinstance(chosen, str) and "\n\nHuman:" in chosen:
                    if "\n\nAssistant:" in chosen and "\n\nAssistant:" in str(rejected):
                        parts_c = chosen.split("\n\nAssistant:")
                        prompt = parts_c[0].replace("\n\nHuman:", "").strip()
                        chosen = parts_c[1].strip()
                        parts_r = str(rejected).split("\n\nAssistant:")
                        rejected = parts_r[1].strip()

                # Handle multi-message conversation arrays (e.g. UltraFeedback / OpenAI format)
                if isinstance(chosen, list):
                    chosen = chosen[-1].get("content", "") if chosen and isinstance(chosen[-1], dict) else str(chosen)
                if isinstance(rejected, list):
                    rejected = rejected[-1].get("content", "") if rejected and isinstance(rejected[-1], dict) else str(rejected)

                # Special case: CodeFeedback / pairwise rating comparisons
                if not rejected and "comparison" in item:
                    comp = item["comparison"]
                    if isinstance(comp, list) and len(comp) >= 2:
                        chosen = comp[0]
                        rejected = comp[1]

                prompt_str = str(prompt).strip()
                chosen_str = str(chosen).strip()
                rejected_str = str(rejected).strip()

                if prompt_str and chosen_str and rejected_str:
                    pairs.append(DPOPreferencePair(
                        prompt=prompt_str,
                        chosen=chosen_str,
                        rejected=rejected_str,
                        domain=self.domain,
                        source=self.name,
                    ))
                    if max_quota and len(pairs) >= max_quota:
                        break

            return pairs
        except ImportError:
            print(f"[HuggingFaceAdapter Warning] 'datasets' library not installed. Cannot load '{self.dataset_name}'.")
            return []
        except Exception as e:
            print(f"[HuggingFaceAdapter Warning] Failed to load '{self.dataset_name}': {e}")
            return []


class SyntheticSeedDPOAdapter(BaseDPOAdapter):
    """Generates high-signal seed preference pairs across coding, math proofs & logical reasoning."""
    def load_pairs(self, max_quota: Optional[int] = None) -> List[DPOPreferencePair]:
        templates = [
            (
                "Write a Python function to find the longest substring without repeating characters.",
                "Here is the optimal sliding window approach with O(n) time and O(min(m, n)) space:\n```python\ndef length_of_longest_substring(s: str) -> int:\n    char_map = {}\n    left = max_len = 0\n    for right, char in enumerate(s):\n        if char in char_map and char_map[char] >= left:\n            left = char_map[char] + 1\n        char_map[char] = right\n        max_len = max(max_len, right - left + 1)\n    return max_len\n```",
                "Finding longest substring is simple. You can use nested loops to check all substrings:\n```python\ndef length(s):\n    return len(set(s))\n```\nHope this helps!",
                "code",
            ),
            (
                "Write a Rust function to check if a binary tree is balanced.",
                "```rust\nuse std::rc::Rc;\nuse std::cell::RefCell;\n\npub struct TreeNode {\n    pub val: i32,\n    pub left: Option<Rc<RefCell<TreeNode>>>,\n    pub right: Option<Rc<RefCell<TreeNode>>>,\n}\n\npub fn is_balanced(root: Option<Rc<RefCell<TreeNode>>>) -> bool {\n    fn check_height(node: &Option<Rc<RefCell<TreeNode>>>) -> Result<i32, ()> {\n        match node {\n            None => Ok(0),\n            Some(n) => {\n                let borrowed = n.borrow();\n                let left = check_height(&borrowed.left)?;\n                let right = check_height(&borrowed.right)?;\n                if (left - right).abs() > 1 { Err(()) } else { Ok(1 + left.max(right)) }\n            }\n        }\n    }\n    check_height(&root).is_ok()\n}\n```",
                "In Rust you just compute height of left and right and subtract them without Result or recursion handling.",
                "code",
            ),
            (
                "Prove that the square root of 2 is irrational.",
                "Proof by contradiction:\n1. Assume $\\sqrt{2} = \\frac{a}{b}$ where $a, b \\in \\mathbb{Z}$ and $\\gcd(a, b) = 1$.\n2. Squaring both sides: $2 = \\frac{a^2}{b^2} \\implies a^2 = 2b^2$.\n3. Since $a^2$ is even, $a$ must be even. Let $a = 2k$.\n4. Substituting: $(2k)^2 = 2b^2 \\implies 4k^2 = 2b^2 \\implies b^2 = 2k^2$.\n5. Thus $b^2$ is even, so $b$ is even.\n6. This contradicts $\\gcd(a, b) = 1$. Therefore, $\\sqrt{2}$ is irrational.",
                "Square root of 2 cannot be written as a fraction. As an AI language model, mathematician Euclid proved this long ago using algebra.",
                "reasoning",
            ),
        ]

        pairs: List[DPOPreferencePair] = []
        for prompt, chosen, rejected, domain in templates:
            pairs.append(DPOPreferencePair(
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
                domain=domain,
                source="synthetic_seed",
            ))
        return pairs
