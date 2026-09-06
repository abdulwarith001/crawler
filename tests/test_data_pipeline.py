"""
Unit and Integration tests for the 8-Stage Data Curation, Deduplication, Decontamination, and Sharding Engine.
"""

import json
import os
import shutil
import tempfile
import numpy as np
import pytest
import torch

from llm.config import get_preset
from llm.data_pipeline import (
    BenchmarkDecontaminator,
    CodeQualityFilter,
    CompositeQualityFilter,
    CorpusManifestGenerator,
    DataPipelineConfig,
    DataPipelineOrchestrator,
    DocumentNormalizer,
    LocalCorpusIngestor,
    MathQualityFilter,
    MinHash,
    PipelineDeduplicator,
    TextQualityFilter,
)
from llm.dataset import ShardedGPTDataset, WeightedDataMixer
from llm.gpt import GPTModel
from llm.tokenizer import ProductionPretokenizer


class TestProductionPretokenizer:
    """Tests for ProductionPretokenizer enhancements."""

    def test_single_digit_splitting(self):
        pretok = ProductionPretokenizer()
        tokens = pretok.pre_tokenize("Formula: 123.45 + 678")
        # All digits should be single tokens
        assert "1" in tokens
        assert "2" in tokens
        assert "3" in tokens
        assert "4" in tokens
        assert "5" in tokens
        assert "123" not in tokens

    def test_code_indentation_runs(self):
        pretok = ProductionPretokenizer()
        code = "def foo():\n    x = 1\n        y = 2"
        tokens = pretok.pre_tokenize(code)
        assert "    " in tokens
        assert "        " in tokens

    def test_special_tokens_preservation(self):
        pretok = ProductionPretokenizer()
        text = "<think> Step 1: verify </think> <solution> x = 1 </solution>"
        tokens = pretok.pre_tokenize(text)
        assert "<think>" in tokens
        assert "</think>" in tokens
        assert "<solution>" in tokens
        assert "</solution>" in tokens


class TestDataPipelineConfig:
    """Tests for DataPipelineConfig YAML loading."""

    def test_load_yaml_config(self):
        config = DataPipelineConfig.from_yaml("config/yaml/data_pipeline.yaml")
        assert config.corpus.target_tokens == 150_000_000_000
        assert config.corpus.min_tokens_required == 50_000_000_000
        assert config.corpus.name == "v3"
        assert config.quality_policy.never_pad_with_low_quality_data is True
        assert config.quality_policy.allow_underfill is True
        assert config.tokenizer.vocab_size == 65536
        assert config.tokenizer.dtype in ("uint16", "uint32")
        assert config.sharding.tokens_per_shard == 50000000
        assert "knowledge_pool" in config.sources
        assert "conversation_pool" in config.sources
        assert "code_pool" in config.sources
        assert "math_pool" in config.sources
        assert "tool_pool" in config.sources
        
        # Sub-sources composition assertions
        assert len(config.sources["knowledge_pool"].sub_sources) == 4
        assert len(config.sources["conversation_pool"].sub_sources) == 3
        assert len(config.sources["code_pool"].sub_sources) == 3
        assert len(config.sources["math_pool"].sub_sources) == 2
        assert len(config.sources["tool_pool"].sub_sources) >= 1


class TestNormalizerAndFilters:
    """Tests for Stage 1 Normalization and Stage 2 Quality Filters."""

    def test_document_normalizer(self):
        norm = DocumentNormalizer()
        raw = "“Hello world”—this is ‘smart’ quotes…\r\n\r\n\r\n\r\nExtra lines."
        clean = norm.normalize(raw)
        assert '"Hello world"' in clean
        assert "'smart'" in clean
        assert "\r" not in clean
        assert "\n\n\n" not in clean

    def test_code_quality_filter_ast_validation(self):
        code_filter = CodeQualityFilter(ast_check=True, min_lines=2)
        valid_code = "def add(a, b):\n    return a + b\n\nprint(add(2, 3))"
        broken_code = "def broken(:\n    return broken syntax"

        passes_valid, _ = code_filter.filter(valid_code, language="python")
        passes_broken, reason = code_filter.filter(broken_code, language="python")

        assert passes_valid is True
        assert passes_broken is False
        assert "SyntaxError" in reason

    def test_math_quality_filter_latex(self):
        math_filter = MathQualityFilter(min_math_density=0.01)
        math_text = "The integral is given by $\\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}$."
        plain_text = "This is just ordinary text without any equations or formulas."

        passes_math, _ = math_filter.filter(math_text)
        passes_plain, _ = math_filter.filter(plain_text)

        assert passes_math is True
        assert passes_plain is False


class TestDeduplicationAndDecontamination:
    """Tests for Stages 3, 4 (Deduplication) and Stage 5 (Decontamination)."""

    def test_exact_and_near_deduplication(self):
        dedup = PipelineDeduplicator(minhash_threshold=0.75, shingle_size=4)
        doc1 = (
            "Python is a high-level general-purpose programming language. "
            "Its design philosophy emphasizes code readability with the use of significant indentation. "
            "Python is dynamically-typed and garbage-collected. "
            "It supports multiple programming paradigms including structured and object-oriented programming."
        )
        doc1_exact = doc1
        doc1_near = (
            "Python is a high-level general-purpose programming language. "
            "Its design philosophy emphasizes code readability with the use of significant indentation. "
            "Python is dynamically-typed and garbage-collected. "
            "It supports various programming paradigms including structured and object-oriented programming."
        )
        doc_different = "Quantum electrodynamics describes how light and matter interact at subatomic scales."

        is_dup1, _ = dedup.is_duplicate(doc1)
        is_dup_exact, reason_exact = dedup.is_duplicate(doc1_exact)
        is_dup_near, reason_near = dedup.is_duplicate(doc1_near)
        is_dup_diff, _ = dedup.is_duplicate(doc_different)

        assert is_dup1 is False
        assert is_dup_exact is True and reason_exact == "EXACT_DUPLICATE"
        assert is_dup_near is True and "NEAR_DUPLICATE" in reason_near
        assert is_dup_diff is False

    def test_benchmark_decontamination(self):
        benchmark_prompt = "def find_first_occurrence(arr: list[int], target: int) -> int: Return index of target."
        decontam = BenchmarkDecontaminator(n_gram_size=8, benchmark_samples=[benchmark_prompt])

        leaked_doc = "Here is a problem: def find_first_occurrence(arr: list[int], target: int) -> int: Return index of target. Solution follows."
        clean_doc = "Binary search works by repeatedly halving the search space in a sorted array."

        is_contam, reason = decontam.is_contaminated(leaked_doc)
        is_clean, _ = decontam.is_contaminated(clean_doc)

        assert is_contam is True
        assert "CONTAMINATED" in reason
        assert is_clean is False


class TestEndToEndShardingAndManifest:
    """Tests for Stages 6, 7, 8: Sharding, Manifest Generation, and Training Integration."""

    def test_full_pipeline_orchestration(self):
        temp_dir = tempfile.mkdtemp(prefix="test_pipeline_")
        
        # 1. Create mock JSONL corpus representing TypeScript crawler output
        corpus_file = os.path.join(temp_dir, "african_data.jsonl")
        with open(corpus_file, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "Yorùbá language is a language spoken in West Africa by ethnic Yoruba people."}) + "\n")
            f.write(json.dumps({"text": "Hausa language is an Afroasiatic language spoken by the Hausa people."}) + "\n")
            f.write(json.dumps({"text": "Igbo language is a principal native language of the Igbo people of Nigeria."}) + "\n")

        ingestor = LocalCorpusIngestor(corpus_file)
        stream = ingestor.stream_documents()

        # Mock simple tokenizer
        class MockTokenizer:
            vocab_size = 32000
            eos_id = 3
            def encode(self, text):
                return [ord(c) % 32000 for c in text]

        output_shards_dir = os.path.join(temp_dir, "shards", "african_data")
        orchestrator = DataPipelineOrchestrator(
            tokenizer=MockTokenizer(),
            output_dir=output_shards_dir,
            domain="text",
            tokens_per_shard=100,  # Small shard chunk for test
            dtype="uint16",
        )

        report = orchestrator.process_document_stream(stream)
        assert report["documents_seen"] == 3
        assert report["documents_kept"] == 3
        assert report["total_tokens"] > 0
        assert report["total_shards"] >= 1

        # Generate Manifest
        manifest_path = os.path.join(temp_dir, "shards", "corpus_manifest.json")
        manifest = CorpusManifestGenerator.generate_manifest(
            output_path=manifest_path,
            tokenizer_info={"path": "mock", "vocab_size": 32000, "dtype": "uint16"},
            domain_reports={"african_data": report},
        )

        assert os.path.exists(manifest_path)
        assert manifest["summary"]["total_documents_kept"] == 3
        assert "african_data" in manifest["domains"]

        # Feed generated shards into ShardedGPTDataset & Model
        ds = ShardedGPTDataset(output_shards_dir, context_length=16, infinite=True)
        it = iter(ds)
        batch_x, batch_y = next(it)
        assert batch_x.shape == (16,)

        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_concurrent_prefetch_stream(self):
        from llm.data_pipeline import ConcurrentPrefetchStream

        def mock_stream(name: str, count: int):
            for i in range(count):
                yield {"text": f"Doc {i} from {name}", "metadata": {"index": i, "stream": name}}

        s1 = mock_stream("stream_1", 20)
        s2 = mock_stream("stream_2", 20)
        s3 = mock_stream("stream_3", 20)

        prefetch = ConcurrentPrefetchStream([s1, s2, s3], max_docs=50, max_memory_mb=10, num_workers=3)
        collected = list(prefetch)

        assert len(collected) == 60
        stream_names = {item["metadata"]["stream"] for item in collected}
        assert stream_names == {"stream_1", "stream_2", "stream_3"}

    def test_manifest_cumulative_merge_and_splits(self):
        """Verify that sequential sharding runs merge domains and splits cumulatively without overwriting."""
        temp_dir = tempfile.mkdtemp()
        manifest_path = os.path.join(temp_dir, "corpus_manifest.json")
        tokenizer_info = {"path": "mock", "vocab_size": 65536, "dtype": "uint16"}

        # Run 1: Text domain (10B tokens, 201 shards)
        text_shards = [{"shard_path": f"data/shards/text/train/shard_{i:04d}.bin", "split": "train", "tokens": 50000000} for i in range(199)]
        text_shards.append({"shard_path": "data/shards/text/val/shard_0000.bin", "split": "val", "tokens": 50000000})
        text_shards.append({"shard_path": "data/shards/text/test/shard_0000.bin", "split": "test", "tokens": 50000000})

        m1 = CorpusManifestGenerator.generate_manifest(
            output_path=manifest_path,
            tokenizer_info=tokenizer_info,
            domain_reports={
                "text": {
                    "total_tokens": 10050000000,
                    "total_shards": 201,
                    "documents_seen": 23000000,
                    "documents_kept": 21000000,
                    "shards": text_shards,
                }
            },
        )

        assert m1["summary"]["total_tokens"] == 10050000000
        assert m1["summary"]["total_shards"] == 201
        assert "text" in m1["domains"]
        assert m1["domains"]["text"]["splits"]["train"]["num_shards"] == 199
        assert m1["domains"]["text"]["splits"]["val"]["num_shards"] == 1
        assert m1["domains"]["text"]["splits"]["test"]["num_shards"] == 1
        assert m1["domains"]["text"]["percentage"] == 100.0

        # Run 2: Code domain (5B tokens, 100 shards) - sequential execution of another source!
        code_shards = [{"shard_path": f"data/shards/code/train/shard_{i:04d}.bin", "split": "train", "tokens": 50000000} for i in range(98)]
        code_shards.append({"shard_path": "data/shards/code/val/shard_0000.bin", "split": "val", "tokens": 50000000})
        code_shards.append({"shard_path": "data/shards/code/test/shard_0000.bin", "split": "test", "tokens": 50000000})

        m2 = CorpusManifestGenerator.generate_manifest(
            output_path=manifest_path,
            tokenizer_info=tokenizer_info,
            domain_reports={
                "code": {
                    "total_tokens": 5000000000,
                    "total_shards": 100,
                    "documents_seen": 10000000,
                    "documents_kept": 9000000,
                    "shards": code_shards,
                }
            },
        )

        # Text MUST be preserved, code added, and tokens/shares recomputed!
        assert "text" in m2["domains"]
        assert "code" in m2["domains"]
        assert m2["summary"]["total_tokens"] == 15050000000
        assert m2["summary"]["total_shards"] == 301
        assert m2["summary"]["total_documents_kept"] == 30000000
        # Text is ~66.78%, Code is ~33.22%
        assert round(m2["domains"]["text"]["percentage"] + m2["domains"]["code"]["percentage"], 1) == 100.0
        assert m2["domains"]["code"]["splits"]["train"]["num_shards"] == 98
        assert m2["domains"]["code"]["splits"]["val"]["num_shards"] == 1
        assert m2["domains"]["code"]["splits"]["test"]["num_shards"] == 1

        shutil.rmtree(temp_dir, ignore_errors=True)

