"""Stage 3 DPO Data Engineering Package."""

from .models import DPOPreferencePair, DPODatasetManifest
from .formatting import DPOFormatter
from .dataset import DPODataset
from .collate import DPODataCollator, dpo_collate_fn
from .adapters import (
    BaseDPOAdapter,
    LocalJSONLDPOAdapter,
    HuggingFaceDPOAdapter,
    SyntheticSeedDPOAdapter,
    NylonIdentityDPOAdapter,
    NylonBehaviorDPOAdapter,
)
from .dedup import DPODeduplicator, NylonIntegrityGuard, DPOIdentityFilter
from .splitting import DPOSplitter
from .manifest import DPODatasetManifestManager
from .pipeline import DPODataPipeline

__all__ = [
    "DPOPreferencePair",
    "DPODatasetManifest",
    "DPOFormatter",
    "DPODataset",
    "DPODataCollator",
    "dpo_collate_fn",
    "BaseDPOAdapter",
    "LocalJSONLDPOAdapter",
    "HuggingFaceDPOAdapter",
    "SyntheticSeedDPOAdapter",
    "NylonIdentityDPOAdapter",
    "NylonBehaviorDPOAdapter",
    "DPODeduplicator",
    "NylonIntegrityGuard",
    "DPOIdentityFilter",
    "DPOSplitter",
    "DPODatasetManifestManager",
    "DPODataPipeline",
]
