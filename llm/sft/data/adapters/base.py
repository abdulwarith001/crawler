"""
Abstract Base Source Adapter for the SFT Data Platform.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Optional
from llm.sft.data.models import SFTSample, SFTMessage, PillarType


class BaseSourceAdapter(ABC):
    """
    Source Adapter Abstract Interface.
    
    Transforms arbitrary raw source records into canonical SFTSample entities.
    Adapters must remain strictly pure: no deduplication, filtering, or mixture
    sampling logic belongs inside adapters.
    """

    adapter_name: str = "base"

    @abstractmethod
    def adapt_record(
        self,
        raw_record: Dict[str, Any],
        source_name: str,
        pillar: PillarType,
        capabilities: Optional[List[str]] = None,
        source_dataset: str = "",
        dataset_revision: str = "main",
        config_hash: str = "",
    ) -> Optional[SFTSample]:
        """
        Convert a single raw dictionary record into an SFTSample.
        
        Returns:
            SFTSample if record is structurally adaptable, None otherwise.
        """
        pass

    def adapt_stream(
        self,
        records: Iterator[Dict[str, Any]],
        source_name: str,
        pillar: PillarType,
        capabilities: Optional[List[str]] = None,
        source_dataset: str = "",
        dataset_revision: str = "main",
        config_hash: str = "",
    ) -> Iterator[SFTSample]:
        """Yield SFTSample instances from an iterator of raw records."""
        for rec in records:
            sample = self.adapt_record(
                raw_record=rec,
                source_name=source_name,
                pillar=pillar,
                capabilities=capabilities,
                source_dataset=source_dataset,
                dataset_revision=dataset_revision,
                config_hash=config_hash,
            )
            if sample is not None:
                yield sample
