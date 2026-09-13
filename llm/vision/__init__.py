"""
Nylon Multimodal Vision Subsystem.

Exports:
    - SpatialMerge2x2: 2x2 row-major spatial token pooling
    - VisionProjector: ~10.5M parameter 2-layer MLP projection bridge
    - VisionEncoderWrapper: ViT wrapper with SigLIP-Base resolution 384x384 support
    - MultimodalInput: Strongly typed multimodal prompt container
    - splice_multimodal_embeddings: Continuous sequence splicing engine
    - ImagePreprocessor: Standardized 384x384 image normalizer
    - MultimodalDataset: PyTorch Dataset for paired image-conversation records
    - MultimodalDataCollator: Dynamic variable-length sequence padding & batch collator
    - splice_multimodal_labels: Label masking aligning with spliced visual tokens
"""

from llm.vision.collator import MultimodalDataCollator, splice_multimodal_labels
from llm.vision.dataset import ImagePreprocessor, MultimodalDataset
from llm.vision.encoder import VisionEncoderWrapper
from llm.vision.lora import LoRALinear, apply_lora_to_model, get_lora_parameters, merge_lora_weights, unmerge_lora_weights
from llm.vision.projector import SpatialMerge2x2, VisionProjector
from llm.vision.splicer import MultimodalInput, splice_multimodal_embeddings

__all__ = [
    "SpatialMerge2x2",
    "VisionProjector",
    "VisionEncoderWrapper",
    "MultimodalInput",
    "splice_multimodal_embeddings",
    "ImagePreprocessor",
    "MultimodalDataset",
    "MultimodalDataCollator",
    "splice_multimodal_labels",
    "LoRALinear",
    "apply_lora_to_model",
    "merge_lora_weights",
    "unmerge_lora_weights",
    "get_lora_parameters",
]
