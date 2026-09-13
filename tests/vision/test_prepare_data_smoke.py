"""
Integration smoke tests for the Nylon Vision Data Preparation CLI.

Verifies:
1. prepare_data streams Hugging Face datasets and saves images to disk.
2. Output JSONL manifests (train.jsonl, val.jsonl) conform to MultimodalDataset schema.
3. MultimodalDataset successfully loads the prepared dataset.
4. Stage 1 and Stage 2 routes to their respective directories.
"""

import json
import os
from unittest.mock import patch
from PIL import Image
import pytest

from cli.vision.prepare_data import prepare_data
from llm.vision.dataset import MultimodalDataset


def _mock_hf_dataset_generator(dataset_name, **kwargs):
    """Generates mock Hugging Face items with valid PIL images."""
    for i in range(20):
        img = Image.new("RGB", (64, 64), color=(i * 10 % 255, 100, 150))
        if "instruct" in dataset_name.lower() or "science" in dataset_name.lower() or "docvqa" in dataset_name.lower():
            yield {
                "image": img,
                "conversations": [
                    {"from": "human", "value": f"<image>\nWhat is shown in section {i}?"},
                    {"from": "gpt", "value": f"Section {i} shows test visual elements."},
                    {"from": "human", "value": "Is there any additional text?"},
                    {"from": "gpt", "value": "No additional text is visible."},
                ],
            }
        else:
            yield {
                "image": img,
                "query": f"Analyze image {i}",
                "caption": f"This is test image caption {i} from {dataset_name}.",
            }


@patch("datasets.load_dataset", side_effect=_mock_hf_dataset_generator)
def test_prepare_data_stage1_smoke(mock_load, tmp_path):
    """Verify Stage 1 streams and generates valid images and JSONL manifests."""
    output_dir = str(tmp_path / "stage1_output")

    train_path, val_path, test_path, total = prepare_data(
        config_path="config/yaml/vision/vision_data.yaml",
        output_dir=output_dir,
        max_samples=10,
        stage=1,
    )

    assert os.path.exists(train_path)
    assert os.path.exists(val_path)
    assert os.path.exists(test_path)
    assert total >= 5

    # Verify JSONL lines and image existence
    with open(train_path, "r") as f:
        train_lines = [json.loads(line) for line in f]

    assert len(train_lines) > 0
    sample = train_lines[0]
    assert "id" in sample
    assert "image" in sample
    assert "conversations" in sample
    assert os.path.exists(sample["image"]), f"Image file not found: {sample['image']}"

    class MockTokenizer:
        vocab = {"<|im_start|>": 1, "<|im_end|>": 2, "user": 4, "assistant": 5}
        def encode(self, s, **kw):
            return [1, 4, 10, 2, 1, 5]

    # Verify compatibility with MultimodalDataset
    dataset = MultimodalDataset(train_path, tokenizer=MockTokenizer())
    assert len(dataset) == len(train_lines)
    first_item = dataset[0]
    assert first_item["has_image"] is True
    assert first_item["image"] is not None
    assert first_item["image"].shape == (3, 384, 384)


@patch("datasets.load_dataset", side_effect=_mock_hf_dataset_generator)
def test_prepare_data_stage2_smoke(mock_load, tmp_path):
    """Verify Stage 2 streams multi-turn instruction datasets."""
    output_dir = str(tmp_path / "stage2_output")

    train_path, val_path, test_path, total = prepare_data(
        config_path="config/yaml/vision/vision_data.yaml",
        output_dir=output_dir,
        max_samples=8,
        stage=2,
    )

    assert os.path.exists(train_path)
    assert os.path.exists(val_path)
    assert os.path.exists(test_path)
    assert total >= 4

    with open(train_path, "r") as f:
        train_lines = [json.loads(line) for line in f]

    assert len(train_lines) > 0
    sample = train_lines[0]
    # Check multi-turn conversation
    assert len(sample["conversations"]) >= 2
    assert sample["conversations"][0]["from"] == "human"
    assert "<image>" in sample["conversations"][0]["value"]
    assert sample["conversations"][1]["from"] == "gpt"


@patch("datasets.load_dataset", side_effect=_mock_hf_dataset_generator)
def test_prepare_data_yaml_output_dir(mock_load, tmp_path):
    """Verify prepare_data resolves output_dir directly from YAML when output_dir is None."""
    import yaml
    custom_yaml = tmp_path / "custom_vision_data.yaml"
    custom_output = tmp_path / "yaml_resolved_dir"

    cfg = {
        "storage": {"output_dir": str(custom_output), "images_subdir": "imgs"},
        "stage1_alignment": {
            "total_target_samples": 5,
            "pillars": {
                "natural_scenes": {"share": 1.0, "hf_dataset": "liuhaotian/LLaVA-Pretrain"}
            }
        },
        "splits": {"train_ratio": 0.8, "seed": 42},
    }
    with open(custom_yaml, "w") as f:
        yaml.dump(cfg, f)

    train_path, val_path, test_path, total = prepare_data(
        config_path=str(custom_yaml),
        output_dir=None,
        max_samples=5,
        stage=1,
    )

    assert os.path.exists(train_path)
    assert os.path.exists(val_path)
    assert os.path.exists(test_path)
    assert str(custom_output) in train_path
    assert os.path.exists(os.path.join(str(custom_output), "imgs"))


def test_prepare_data_deduplication(tmp_path):
    """Verify that identical images are detected via MD5 and skipped to prevent dataset pollution."""
    identical_img = Image.new("RGB", (32, 32), color=(255, 0, 0))

    def _mock_duplicate_generator(*args, **kwargs):
        # Return 5 items with the EXACT same image
        for i in range(5):
            yield {
                "image": identical_img,
                "query": f"Query {i}",
                "caption": f"Caption {i}",
            }

    with patch("datasets.load_dataset", side_effect=_mock_duplicate_generator):
        import yaml
        custom_yaml = tmp_path / "dedup_data.yaml"
        custom_output = tmp_path / "dedup_output"

        cfg = {
            "stage1_alignment": {
                "total_target_samples": 5,
                "pillars": {
                    "ocr_documents": {
                        "share": 1.0,
                        "datasets": [{"name": "test_ds", "hf_dataset": "test/ds", "split": "train", "weight": 1.0}]
                    }
                }
            },
            "splits": {"train_ratio": 1.0, "seed": 42},
        }
        with open(custom_yaml, "w") as f:
            yaml.dump(cfg, f)

        train_path, val_path, test_path, total = prepare_data(
            config_path=str(custom_yaml),
            output_dir=str(custom_output),
            max_samples=5,
            stage=1,
        )

        # Only 1 unique image should be saved, remaining 4 must be dropped
        assert total == 1
        with open(train_path, "r") as f:
            lines = [json.loads(l) for l in f]
        assert len(lines) == 1


def test_prepare_data_official_splits_preservation(tmp_path):
    """Verify that official train and validation splits are preserved without leakage."""
    def _mock_split_generator(dataset_name, split="train", **kwargs):
        for i in range(10):
            img = Image.new("RGB", (32, 32), color=(i * 20 % 255, 50, 100))
            yield {
                "image": img,
                "query": f"Question from {split} {i}",
                "caption": f"Official {split} response {i}",
            }

    with patch("datasets.load_dataset", side_effect=_mock_split_generator):
        import yaml
        custom_yaml = tmp_path / "splits_data.yaml"
        custom_output = tmp_path / "splits_output"

        cfg = {
            "stage1_alignment": {
                "total_target_samples": 10,
                "pillars": {
                    "ocr_documents": {
                        "share": 1.0,
                        "datasets": [
                            {
                                "name": "official_split_ds",
                                "hf_dataset": "test/ds",
                                "split": "train",
                                "val_split": "validation",
                                "weight": 1.0,
                            }
                        ]
                    }
                }
            },
            "splits": {
                "strategy": "dataset_defined_when_available",
                "fallback": {"train_ratio": 0.8, "val_ratio": 0.2},
            },
        }
        with open(custom_yaml, "w") as f:
            yaml.dump(cfg, f)

        train_path, val_path, test_path, total = prepare_data(
            config_path=str(custom_yaml),
            output_dir=str(custom_output),
            max_samples=10,
            stage=1,
        )

        with open(train_path, "r") as f:
            train_lines = [json.loads(l) for l in f]
        with open(val_path, "r") as f:
            val_lines = [json.loads(l) for l in f]

        assert len(train_lines) > 0
        assert len(val_lines) > 0
        # Check that train lines only contain 'train' and val lines contain 'validation'
        assert "train" in train_lines[0]["conversations"][1]["value"]
        assert "validation" in val_lines[0]["conversations"][1]["value"]


def test_prepare_data_image_sanity_guard(tmp_path):
    """Verify that corrupt or degenerate images (<32px) are rejected by the sanity guard."""
    from cli.vision.prepare_data import extract_and_normalize_image, sanitize_conversations

    # 1. Degenerate image (< 32px)
    tiny_img = Image.new("RGB", (10, 10))
    res = extract_and_normalize_image({"image": tiny_img})
    assert res is None, "Tiny image should be rejected by sanity guard"

    # 2. Extreme aspect ratio (1000 x 10)
    skinny_img = Image.new("RGB", (1000, 10))
    res2 = extract_and_normalize_image({"image": skinny_img})
    assert res2 is None, "Degenerate aspect ratio should be rejected"

    # 3. Healthy image (RGBA -> RGB normalization)
    rgba_img = Image.new("RGBA", (100, 100), color=(50, 100, 150, 200))
    res3 = extract_and_normalize_image({"image": rgba_img})
    assert res3 is not None
    im, raw = res3
    assert im.mode == "RGB"

    # 4. Conversation sanitation
    bad_conv = [{"from": "human", "value": ""}, {"from": "gpt", "value": "Valid"}]
    assert sanitize_conversations(bad_conv) is None

    # 5. Missing <image> anchor gets inserted automatically
    raw_conv = [{"from": "human", "value": "Hello world"}, {"from": "gpt", "value": "Hi there"}]
    clean_conv = sanitize_conversations(raw_conv)
    assert clean_conv is not None
    assert clean_conv[0]["value"].startswith("<image>\n")


def test_run_preflight_validation():
    """Verify that run_preflight_validation dry-runs without errors."""
    from cli.vision.prepare_data import run_preflight_validation

    def _mock_single_sample(*args, **kwargs):
        img = Image.new("RGB", (64, 64), color=(100, 150, 200))
        yield {
            "image": img,
            "query": "Test query",
            "caption": "Test caption",
        }

    with patch("datasets.load_dataset", side_effect=_mock_single_sample):
        success = run_preflight_validation("config/yaml/vision/vision_data.yaml", stage=1)
        assert success is True


def test_multiple_choice_reasoning_extraction():
    """Verify that multiple-choice datasets format choices, answers, and balanced <think> traces."""
    from cli.vision.prepare_data import extract_conversations_from_item

    # 1. Concise direct answer path (~60% partition)
    item_concise = {
        "question": "Which of these states is farthest north?",
        "choices": ["West Virginia", "Louisiana", "Arizona", "Oklahoma"],
        "answer": 0,
        "solution": "Look at the compass rose. West Virginia is farthest north.",
    }
    convs_concise = extract_conversations_from_item(item_concise)
    assert convs_concise is not None
    assert "Choices:" in convs_concise[0]["value"]
    assert convs_concise[1]["value"] == "The correct answer is A. West Virginia."

    # 2. Detailed thinking reasoning path (~40% partition with substantive solution)
    item_think = {
        "question": "Question 0",
        "choices": ["X", "Y"],
        "answer": 0,
        "solution": "Step 1: Check the given condition. Step 2: Compare X with Y to determine the outcome.",
    }
    convs_think = extract_conversations_from_item(item_think)
    assert convs_think is not None
    assert "<think>" in convs_think[1]["value"] and "</think>" in convs_think[1]["value"]
    assert "Step 1: Check the given condition" in convs_think[1]["value"]
    assert "The correct answer is A. X." in convs_think[1]["value"]



def test_choice_double_period_and_casing_normalization():
    """Verify trailing period removal (preventing '..') and boolean casing normalization."""
    from cli.vision.prepare_data import extract_conversations_from_item

    # 1. Choice with trailing period
    item_choice = {
        "question": "What would happen?",
        "options": ["Population increases.", "Fish population would decrease."],
        "answer": 1,
    }
    convs1 = extract_conversations_from_item(item_choice)
    assert convs1 is not None
    # Must end with exactly single period, not '..'
    assert convs1[1]["value"] == "The correct answer is B. Fish population would decrease."

    # 2. Boolean lowercase answer normalization
    item_bool = {
        "question": "Is the sky blue?",
        "multiple_choice_answer": "yes",
    }
    convs2 = extract_conversations_from_item(item_bool)
    assert convs2 is not None
    assert convs2[1]["value"] == "Yes"





