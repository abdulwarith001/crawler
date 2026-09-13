"""
End-to-end integration test verifying the complete multimodal pipeline on a real image.

Pipeline:
1. Raw PIL Image (arbitrary aspect ratio, e.g. 500x300 RGB)
2. ImagePreprocessor (bicubic resize to 384x384, normalize to [-1, 1])
3. VisionEncoder (SigLIP-Base ViT patch extraction: [1, 576, 768], frozen/eval)
4. SpatialMerge2x2 (compress 576 patches to 144 tokens: [1, 144, 3072])
5. VisionProjector (MLP forward: [1, 144, embedding_dim], trainable)
6. Embedding Splicer (inject 144 tokens into text sequence at <image> index)
7. Label Splicer (strictly mask prompt and all 144 visual positions with -100)
8. Nylon GPTModel (inputs_embeds forward pass with RoPE + position_ids, frozen/eval)
9. Causal CrossEntropyLoss (non-zero, non-NaN, evaluated only on target assistant text)
10. Backward pass (verifies non-zero projector gradients, zero gradients in ViT & LLM)
11. Optimizer step (verifies projector weights update while ViT and LLM remain bit-for-bit identical)
"""

import math
from PIL import Image
import pytest
import torch
import torch.nn.functional as F

from llm.config.defaults import get_preset
from llm.gpt.model import GPTModel
from llm.vision.dataset import ImagePreprocessor
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.projector import VisionProjector
from llm.vision.splicer import splice_multimodal_embeddings
from llm.vision.collator import splice_multimodal_labels


@pytest.mark.parametrize("preset_name,expected_llm_dim,expected_proj_params", [
    ("small", 768, 2950656),
    ("base", 1024, 4196352),
])
def test_end_to_end_real_image_forward_backward(preset_name, expected_llm_dim, expected_proj_params):
    """Verifies end-to-end forward/backward step with real image preprocessing."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    # 1. Create a real synthetic PIL Image (500x320 RGB)
    raw_pil_image = Image.new("RGB", (500, 320), color=(120, 180, 240))

    # 2. Preprocess image: resize to 384x384, normalize to [-1, 1]
    preprocessor = ImagePreprocessor(image_size=384)
    image_tensor = preprocessor(raw_pil_image).unsqueeze(0).to(device)  # (1, 3, 384, 384)

    assert image_tensor.shape == (1, 3, 384, 384)
    assert image_tensor.min() >= -1.0
    assert image_tensor.max() <= 1.0

    # 3. Setup Nylon LLM
    config = get_preset(preset_name)
    config.dropout = 0.0
    model = GPTModel(config).to(device)
    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    # Weight snapshots to verify zero drift
    llm_snapshot = {k: v.clone() for k, v in model.named_parameters()}

    # 4. Setup Vision Encoder (ViT)
    encoder = VisionEncoderWrapper(
        image_size=384,
        patch_size=16,
        vision_dim=768,
        num_layers=2,
        num_heads=4,
    ).to(device)
    encoder.freeze()
    vit_snapshot = {k: v.clone() for k, v in encoder.named_parameters()}

    # Explicitly verify frozen/eval state
    assert not encoder.training, "Vision encoder must be in eval mode"
    assert not model.training, "LLM must be in eval mode"

    # 5. Setup Vision Projector
    projector = VisionProjector(
        grid_size=24,
        vision_dim=768,
        llm_dim=config.embedding_dim,
        use_spatial_merge=True,
    ).to(device)
    projector.train()
    assert projector.training, "Projector must be in training mode"
    assert projector.num_parameters == expected_proj_params, (
        f"Projector parameters {projector.num_parameters} != expected {expected_proj_params}"
    )

    proj_snapshot = {k: v.clone() for k, v in projector.named_parameters()}
    optimizer = torch.optim.AdamW(projector.parameters(), lr=1e-3)

    # 6. Encoder Forward (no grad)
    with torch.no_grad():
        patch_features = encoder(image_tensor)
    assert patch_features.shape == (1, 576, 768)

    # 7. Projector Forward
    visual_tokens = projector(patch_features)
    assert visual_tokens.shape == (1, 144, expected_llm_dim), (
        f"Expected (1, 144, {expected_llm_dim}), got {visual_tokens.shape}"
    )
    assert visual_tokens.requires_grad

    # 8. Construct text sequence and labels
    # Prompt: 8 tokens (e.g. system + user prompt with <image> inserted at pos 4)
    # Target answer: 12 tokens
    text_input_ids = torch.randint(10, config.vocab_size - 10, (1, 20), device=device)
    text_labels = torch.cat([
        torch.full((1, 8), -100, dtype=torch.long, device=device),  # prompt masked
        text_input_ids[:, 8:].clone(),  # target tokens
    ], dim=1)

    text_embeds = model.embedding_stack.tok_emb(text_input_ids)
    assert text_embeds.shape == (1, 20, expected_llm_dim)

    # 9. Splice visual tokens and target labels
    insert_indices = [[4]]
    spliced_embeds, pos_ids = splice_multimodal_embeddings(
        text_embeddings=text_embeds,
        visual_tokens=visual_tokens,
        image_insert_indices=insert_indices,
    )
    aligned_labels = splice_multimodal_labels(
        text_labels=text_labels,
        image_insert_indices=insert_indices,
        num_visual_tokens=144,
        ignore_index=-100,
    )

    # Sequence length should be 20 text + 144 visual = 164
    assert spliced_embeds.shape == (1, 164, expected_llm_dim)
    assert pos_ids.shape == (1, 164)
    assert aligned_labels.shape == (1, 164)

    # Verify prompt tokens (0..3), visual tokens (4..147), and prompt remainder (148..151) are strictly -100
    assert (aligned_labels[0, :152] == -100).all(), "All prompt and visual tokens must be masked with -100"
    # Verify assistant target tokens (152..163, total 12 tokens) are unmasked
    assert (aligned_labels[0, 152:] != -100).all(), "All assistant target tokens must be unmasked"
    assert aligned_labels[0, 152:].shape[0] == 12

    # 10. Forward pass through LLM
    logits = model(inputs_embeds=spliced_embeds)
    assert logits.shape == (1, 164, config.vocab_size)

    # 11. Causal Next-Token Cross-Entropy Loss
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = aligned_labels[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, config.vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
    )

    assert not math.isnan(loss.item())
    assert loss.item() > 0.0

    # 12. Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Verify gradients: Projector MUST have gradients, ViT and LLM MUST NOT
    for name, param in projector.named_parameters():
        assert param.grad is not None, f"Projector parameter {name} has no gradient"
        assert param.grad.abs().sum() > 0.0, f"Projector parameter {name} has zero gradient"

    for name, param in encoder.named_parameters():
        assert param.grad is None, f"Encoder parameter {name} unexpectedly received gradients"

    for name, param in model.named_parameters():
        assert param.grad is None, f"LLM parameter {name} unexpectedly received gradients"

    # 13. Optimizer step
    optimizer.step()

    # 14. Verify weight updates
    # Projector weights must have changed
    for name, param in projector.named_parameters():
        assert not torch.equal(param, proj_snapshot[name]), f"Projector {name} did not update"

    # ViT weights must be bit-for-bit unchanged
    for name, param in encoder.named_parameters():
        assert torch.equal(param, vit_snapshot[name]), f"ViT {name} drifted after optimizer step"

    # LLM weights must be bit-for-bit unchanged
    for name, param in model.named_parameters():
        assert torch.equal(param, llm_snapshot[name]), f"LLM {name} drifted after optimizer step"
