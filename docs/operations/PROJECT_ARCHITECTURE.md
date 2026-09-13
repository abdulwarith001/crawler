# Project Architecture & Deep Engineering Documentation

> **Role**: Senior Machine Learning Systems Engineer  
> **Target Audience**: Core ML Systems Engineers, Infrastructure Engineers, and Researchers.  
> **Scope**: Complete specification of the Python LLM codebase (`llm/`, `cli/`, `train.py`, `generate.py`, `encode_corpus.py`, `train_tokenizer.py`, `inspect_*.py`).

---

## 1. Folder Tree

```text
crawler/
├── train.py                              # Root entrypoint wrapper for training pipeline
├── generate.py                           # Root entrypoint wrapper for text generation
├── encode_corpus.py                      # Root entrypoint wrapper for binary corpus encoding
├── train_tokenizer.py                    # Root entrypoint wrapper for BPE tokenizer training
├── inspect_attention.py                  # Root entrypoint wrapper for attention inspection
├── inspect_config.py                     # Root entrypoint wrapper for config inspection
├── inspect_cross_entropy.py              # Root entrypoint wrapper for loss inspection
├── inspect_dataloader.py                 # Root entrypoint wrapper for dataloader inspection
├── inspect_dataset.py                    # Root entrypoint wrapper for dataset inspection
├── inspect_feedforward.py                # Root entrypoint wrapper for feedforward inspection
├── inspect_gpt_model.py                  # Root entrypoint wrapper for GPT model inspection
├── inspect_layernorm.py                  # Root entrypoint wrapper for LayerNorm inspection
├── inspect_optimizer.py                  # Root entrypoint wrapper for optimizer inspection
├── inspect_positional_embedding.py       # Root entrypoint wrapper for pos embedding inspection
├── inspect_scheduler.py                  # Root entrypoint wrapper for scheduler inspection
├── inspect_token_embedding.py            # Root entrypoint wrapper for token embedding inspection
├── inspect_trainer.py                    # Root entrypoint wrapper for trainer inspection
├── inspect_transformer_block.py          # Root entrypoint wrapper for transformer block inspection
├── cli/                                  # Command-Line Interfaces & Tooling Subsystem
│   ├── train.py                          # Full model training CLI runner
│   ├── generate.py                       # Interactive REPL & single-prompt generator CLI
│   ├── encode_corpus.py                  # Corpus binary dataset pretokenization CLI
│   ├── inspect_attention.py              # Visualizer/Inspector for MultiHeadAttention
│   ├── inspect_config.py                 # Visualizer/Inspector for Preset Configurations
│   ├── inspect_cross_entropy.py          # Visualizer/Inspector for Causal CrossEntropyLoss
│   ├── inspect_dataloader.py             # Visualizer/Inspector for DataLoader & BatchCollator
│   ├── inspect_dataset.py                # Visualizer/Inspector for TextDataset & Context Windows
│   ├── inspect_feedforward.py            # Visualizer/Inspector for FeedForward / SwiGLU / GeLU
│   ├── inspect_gpt_model.py              # Visualizer/Inspector for full GPTModel architecture
│   ├── inspect_layernorm.py              # Visualizer/Inspector for GPTLayerNorm
│   ├── inspect_optimizer.py              # Visualizer/Inspector for AdamW & Weight Decay Groups
│   ├── inspect_positional_embedding.py   # Visualizer/Inspector for Positional Embeddings
│   ├── inspect_scheduler.py              # Visualizer/Inspector for Cosine/Warmup Schedulers
│   ├── inspect_token_embedding.py        # Visualizer/Inspector for Token Embeddings
│   ├── inspect_trainer.py                # Visualizer/Inspector for Trainer & Checkpoint Engine
│   └── inspect_transformer_block.py      # Visualizer/Inspector for GPTTransformerBlock
└── llm/                                  # Core Production PyTorch LLM Engine
    ├── attention/                        # Multi-Head Causal Self-Attention Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── benchmark.py                  # Performance & throughput benchmarking for attention
    │   ├── causal_mask.py                # Causal lower-triangular mask matrix generator
    │   ├── config.py                     # AttentionConfig Zod/Pydantic-style configuration
    │   ├── exceptions.py                 # Attention-specific domain exceptions
    │   ├── head_merger.py                # Multi-head tensor concatenation & projection
    │   ├── head_splitter.py              # Hidden state splitting into multi-head tensor format
    │   ├── multi_head_attention.py       # MultiHeadAttention PyTorch nn.Module
    │   ├── projections.py                # Linear Q, K, V, and Output projections
    │   ├── scaled_dot_product.py         # Scaled dot-product attention calculation engine
    │   ├── statistics.py                 # Attention activation & norm statistics tracker
    │   └── validator.py                  # Tensor dimension & head divisibility validator
    ├── config/                           # Hierarchical Configuration Engine
    │   ├── __init__.py                   # Package exports
    │   ├── defaults.py                   # Preset factory ('tiny', 'small', 'medium', 'large')
    │   ├── device_config.py              # PyTorch device resolver (cuda, mps, cpu)
    │   ├── exceptions.py                 # Configuration validation exceptions
    │   ├── generation_config.py          # Temperature, top-k, top-p, penalty config
    │   ├── model_config.py               # Central ModelConfig dataclass with validation
    │   ├── precision_config.py           # Floating point precision configuration
    │   ├── tokenizer_config.py           # BPE Tokenizer training configuration
    │   ├── training_config.py            # Hyperparameter & training loop configuration
    │   └── validation.py                 # Central config cross-field consistency validator
    ├── dataloader/                       # High-Throughput Batch DataLoader Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── batch.py                      # Batch dataclass container with pin_memory support
    │   ├── benchmark.py                  # Dataloader throughput benchmarking
    │   ├── collator.py                   # Dynamic Causal BatchCollator (Input vs Target shifting)
    │   ├── config.py                     # DataloaderConfig validation
    │   ├── dataloader.py                 # PyTorch DataLoader wrapper with prefetching
    │   ├── datamodule.py                 # Train/Val DataModule splitter
    │   ├── exceptions.py                 # Dataloader-specific exceptions
    │   ├── prefetcher.py                 # Async CUDA stream prefetcher
    │   └── sampler.py                    # Sequential & Shuffled Chunk Sampler
    ├── dataset/                          # Tokenized Corpus Dataset Engine
    │   ├── __init__.py                   # Package exports
    │   ├── config.py                     # DatasetConfig dataclass
    │   ├── context_window.py             # Slidewindow chunking helper
    │   ├── dataset.py                    # PyTorch Dataset implementation for binary token corpora
    │   ├── dataset_builder.py            # Factory builder for dataset instantiation
    │   ├── dataset_loader.py            # On-disk binary uint16/uint32 memory-mapped loader
    │   ├── exceptions.py                 # Dataset loading exceptions
    │   ├── metadata.py                   # Corpus metadata and token statistics container
    │   └── sample_generator.py           # Random batch sampling generator
    ├── embedding/                        # Token Embedding Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── benchmark.py                  # Embedding lookup throughput benchmark
    │   ├── config.py                     # TokenEmbeddingConfig definition
    │   ├── embedding_initializer.py      # Normal/Xavier initialization engine for embeddings
    │   ├── embedding_statistics.py       # Norm & variance statistics tracker
    │   ├── embedding_utils.py            # Weight extraction & vocabulary mapping helpers
    │   ├── exceptions.py                 # Embedding exceptions
    │   └── token_embedding.py            # TokenEmbedding PyTorch nn.Module
    ├── encoder/                          # Pretokenization & Corpus Binary Encoding
    │   ├── __init__.py                   # Package exports
    │   ├── binary_serializer.py          # High-performance uint16/uint32 binary file writer
    │   ├── config.py                     # CorpusEncoderConfig
    │   ├── corpus_encoder.py             # Parallel multi-process corpus encoder engine
    │   ├── corpus_reader.py              # Raw JSON/TXT file reader stream
    │   ├── dataset_splitter.py           # Train/Val/Test binary token dataset splitter
    │   ├── document_encoder.py           # Single-document string pretokenization encoder
    │   ├── exceptions.py                 # Encoding exceptions
    │   └── metadata_generator.py         # Binary metadata JSON generator
    ├── feedforward/                      # Position-wise Feed-Forward Network Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── activation.py                 # GeLU / SwiGLU activation functions
    │   ├── benchmark.py                  # FFN layer throughput benchmark
    │   ├── config.py                     # FeedForwardConfig
    │   ├── exceptions.py                 # FFN exceptions
    │   ├── feed_forward.py               # FeedForward PyTorch nn.Module (Linear -> Act -> Linear)
    │   ├── initializer.py                # Specialized GPT-2 scaling weight initializers
    │   ├── statistics.py                 # Hidden state activation norm tracker
    │   └── validator.py                  # Hidden dimension divisibility validator
    ├── gpt/                              # Master GPT Model Architecture
    │   ├── __init__.py                   # Package exports
    │   ├── benchmark.py                  # End-to-end model forward/backward benchmark
    │   ├── config.py                     # GPTConfig wrapper
    │   ├── embedding_stack.py            # Combined Token + Positional embedding stack
    │   ├── exceptions.py                 # InvalidGPTConfigError domain exception
    │   ├── language_model_head.py        # LM Head linear projection layer
    │   ├── model.py                      # Master GPTModel PyTorch nn.Module
    │   ├── statistics.py                 # Full model parameter & gradient norm counter
    │   ├── validator.py                  # Model architecture integrity validator
    │   └── weight_tying.py               # Token Embedding & LM Head weight-tying engine
    ├── loss/                             # Causal Cross-Entropy Loss Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── benchmark.py                  # Loss computation benchmark
    │   ├── config.py                     # LossConfig definition
    │   ├── cross_entropy.py              # CausalCrossEntropyLoss PyTorch nn.Module
    │   ├── exceptions.py                 # Loss computation exceptions
    │   ├── ignore_mask.py                # Padding token masking helper
    │   ├── label_shift.py                # Autoregressive target label shifting (logits[:, :-1] vs targets[:, 1:])
    │   ├── statistics.py                 # Per-token perplexity and cross-entropy loss tracker
    │   └── validator.py                  # Logits vs Targets dimension validator
    ├── normalization/                    # Layer Normalization Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── benchmark.py                  # LayerNorm throughput benchmark
    │   ├── config.py                     # LayerNormConfig definition
    │   ├── exceptions.py                 # LayerNorm exceptions
    │   ├── initializer.py                # Gamma (ones) and Beta (zeros) initializer
    │   ├── layer_norm.py                 # GPTLayerNorm PyTorch nn.Module (Epsilon, elementwise_affine)
    │   ├── statistics.py                 # Mean & variance statistics collector
    │   └── validator.py                  # Hidden state dimension validator
    ├── optimizer/                        # AdamW & Decayed Parameter Group Optimization
    │   ├── __init__.py                   # Package exports
    │   ├── adamw.py                      # AdamW optimizer constructor & weight decay separation
    │   ├── benchmark.py                  # Optimizer step throughput benchmark
    │   ├── config.py                     # AdamWConfig definition (lr, betas, eps, weight_decay)
    │   ├── exceptions.py                 # Optimizer configuration exceptions
    │   ├── gradient_clipping.py          # Global gradient norm clipping engine (clip_grad_norm_)
    │   ├── parameter_groups.py           # 2D weight vs 1D bias/LayerNorm parameter separator
    │   ├── statistics.py                 # Gradient norm and parameter norm tracker
    │   └── validator.py                  # Hyperparameter range validator
    ├── positional_embedding/             # Learned Absolute Positional Embedding Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── benchmark.py                  # Positional embedding lookup benchmark
    │   ├── config.py                     # PositionalEmbeddingConfig definition
    │   ├── exceptions.py                 # Positional embedding exceptions
    │   ├── initializer.py                # Normal distribution weight initializer
    │   ├── input_embedding.py            # Combined Token + Position adder module
    │   ├── position_generator.py         # Position index tensor generator (0..L-1)
    │   ├── positional_embedding.py       # PositionalEmbedding PyTorch nn.Module
    │   ├── statistics.py                 # Positional embedding norm tracker
    │   └── validator.py                  # Max context length bound validator
    ├── scheduler/                        # Learning Rate Scheduler Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── base_scheduler.py             # Abstract BaseLRScheduler interface
    │   ├── benchmark.py                  # LR schedule curve generator
    │   ├── config.py                     # SchedulerConfig definition
    │   ├── constant_scheduler.py         # Constant LR schedule implementation
    │   ├── cosine_scheduler.py           # Cosine Annealing with Warmup schedule implementation
    │   ├── exceptions.py                 # Scheduler exceptions
    │   ├── polynomial_scheduler.py       # Polynomial decay schedule implementation
    │   ├── scheduler_factory.py          # LRSchedulerFactory builder
    │   ├── statistics.py                 # Current LR tracker
    │   ├── validator.py                  # Warmup vs total steps validator
    │   └── warmup_scheduler.py           # Linear warmup wrapper schedule
    ├── tokenizer/                        # Byte-Pair Encoding (BPE) Tokenizer Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── bpe.py                        # Core BPE merge pair learning algorithm
    │   ├── config.py                     # TokenizerConfig definition
    │   ├── decoder.py                    # Byte chunk to UTF-8 text decoder
    │   ├── encoder.py                    # Text to Integer Token ID encoder
    │   ├── normalizer.py                 # Text normalizer (NFKC, whitespace handling)
    │   ├── pretokenizer.py               # Regex-based pre-token splitter (GPT-2 regex pattern)
    │   ├── serializer.py                 # Tokenizer JSON/TXT artifact loader & saver
    │   ├── tokenizer.py                  # Public Tokenizer facade class
    │   ├── trainer.py                    # Corpus BPE trainer engine
    │   └── vocabulary.py                 # Vocabulary mapping & special token registry
    ├── trainer/                          # End-to-End Model Training Pipeline Engine
    │   ├── __init__.py                   # Package exports
    │   ├── benchmark.py                  # Step time & throughput benchmark
    │   ├── checkpoint_manager.py         # PyTorch .pt checkpoint saver & restorer
    │   ├── config.py                     # Master TrainerConfig definition
    │   ├── evaluator.py                  # Validation loop cross-entropy evaluator
    │   ├── exceptions.py                 # Trainer exceptions
    │   ├── logger.py                     # Structured console & metric logger
    │   ├── metrics.py                    # Loss, perplexity, and time metrics collector
    │   ├── progress.py                   # Training progress bar & ETA tracker
    │   ├── trainer.py                    # Central Trainer orchestrator class
    │   ├── training_loop.py              # Iterative step-by-step PyTorch training execution
    │   └── validator.py                  # Model & Dataloader compatibility validator
    ├── transformer/                      # GPT Transformer Block Subsystem
    │   ├── __init__.py                   # Package exports
    │   ├── benchmark.py                  # Transformer block forward/backward benchmark
    │   ├── block_statistics.py          # Layer output variance & residual norm tracker
    │   ├── config.py                     # TransformerBlockConfig definition
    │   ├── exceptions.py                 # Transformer block exceptions
    │   ├── residual.py                   # Pre-LayerNorm Residual Connection wrapper
    │   ├── transformer_block.py          # GPTTransformerBlock PyTorch nn.Module
    │   └── validator.py                  # Block dimension & head consistency validator
    ├── evaluation/                       # Base Foundation Model Evaluation Platform
    │   ├── benchmarks/                   # Academic multiple-choice adapters (MMLU, ARC, HellaSwag)
    │   ├── calibration.py                # Model confidence & expected calibration error
    │   ├── code_evaluator.py             # Base code execution evaluation
    │   ├── contamination_auditor.py      # 13-gram test contamination auditor
    │   ├── context_evaluator.py          # Context length scaling ladder
    │   ├── lm_harness.py                 # Perplexity and cross-entropy evaluation
    │   ├── mcq_engine.py                 # Log-likelihood multiple-choice engine
    │   └── report_generator.py           # Base model evaluation report generator
    └── sft/                              # Stage 2 Supervised Fine-Tuning (Nylon V1)
        ├── data/                         # SFT Multi-Pillar Data Engineering Platform
        │   ├── adapters/                 # Alpaca, ShareGPT, Messages raw schema adapters
        │   ├── classification/           # Capability and pillar taggers
        │   ├── constraints/              # Deterministic synthetic constraint generation
        │   ├── contamination/            # Multi-method benchmark contamination filter
        │   ├── dedup/                    # Global cross-pillar deduplication (Exact + MinHash)
        │   ├── persona/                  # 80 Nylon V1 curated identity Q&A pairs
        │   ├── quality/                  # FluffFilter, IdentityFilter, QualityEngine
        │   ├── sampling/                 # Deterministic 4-pillar mixture sampler (35/30/25/10)
        │   ├── splitting/                # Leakage-safe 95/5 train/validation splitter
        │   ├── validation/               # Code fence repair and turn sequence validators
        │   ├── config.py                 # Data pipeline configuration loader
        │   ├── contract.py               # Dataset contract hard invariant validator
        │   ├── manifest.py               # Token accounting and SHA-256 lineage manifest
        │   └── pipeline.py               # Master data pipeline coordinator
        ├── train/                        # SFT Training Platform
        │   ├── collate.py                # Dynamic padding batch collation
        │   ├── dataset.py                # SFT PyTorch Dataset loader & truncation
        │   ├── formatting.py             # Canonical conversation formatting (System, User, Assistant)
        │   └── masking.py                # Target token loss masking (-100 on prompts)
        └── eval/                         # Post-SFT Instruction & Generation Evaluation Platform
            ├── code_evaluator.py         # Sandboxed Pass@1 code execution (HumanEval & MBPP)
            ├── constraint_evaluator.py   # IFEval-style JSON/YAML/word-limit constraint evaluator
            ├── delta_comparator.py       # Base vs. SFT performance delta tracker
            ├── models.py                 # Evaluation dataclasses & config schemas
            ├── persona_evaluator.py      # Nylon V1 identity & zero competitor leakage auditor
            ├── reasoning_evaluator.py    # Multi-step GSM8K math reasoning evaluator
            ├── report_generator.py       # summary.json & EVALUATION_REPORT.md generator
            ├── runner.py                 # Master evaluation orchestrator
            └── safety_evaluator.py       # Malicious refusal vs. false-refusal precision
```

---

## 2. File-by-File General Specification

### Entrypoint & Wrapper Files (Root & CLI)

#### `train.py` / `cli/train.py`
- **File Path**: `train.py` (wrapper), `cli/train.py` (implementation)
- **Purpose**: Master CLI entrypoint for training GPT models from binary tokenized corpora.
- **Dependencies**: `torch`, `llm.config.defaults`, `llm.trainer.trainer`, `llm.dataloader.datamodule`, `llm.tokenizer.tokenizer`, `llm.gpt.model`.
- **Imports**: `argparse`, `os`, `sys`, `torch`, `llm.config.defaults.get_preset`, `llm.gpt.model.GPTModel`, `llm.trainer.trainer.Trainer`, `llm.dataloader.datamodule.DataModule`.
- **Public Classes**: None.
- **Public Functions**: `main(args_list: Optional[List[str]]) -> int`
- **Entry Points**: Executes `sys.exit(main())` when invoked from shell.

#### `generate.py` / `cli/generate.py`
- **File Path**: `generate.py` (wrapper), `cli/generate.py` (implementation)
- **Purpose**: CLI interactive REPL and single-prompt auto-regressive generation interface.
- **Dependencies**: `torch`, `llm.config.defaults`, `llm.gpt.model`, `llm.tokenizer.tokenizer`.
- **Imports**: `argparse`, `os`, `sys`, `torch`, `torch.nn.functional as F`, `llm.config.defaults.get_preset`, `llm.gpt.model.GPTModel`, `llm.tokenizer.tokenizer.Tokenizer`.
- **Public Classes**: None.
- **Public Functions**: `generate_tokens(...) -> str`, `main(args_list: Optional[List[str]]) -> int`
- **Entry Points**: Executes `sys.exit(main())` when invoked from shell.

#### `encode_corpus.py` / `cli/encode_corpus.py`
- **File Path**: `encode_corpus.py` (wrapper), `cli/encode_corpus.py` (implementation)
- **Purpose**: Converts raw JSON/JSONL dataset files into uint16/uint32 binary token arrays on disk.
- **Dependencies**: `llm.encoder.corpus_encoder`, `llm.tokenizer.tokenizer`.
- **Imports**: `argparse`, `os`, `sys`, `llm.encoder.corpus_encoder.CorpusEncoder`, `llm.tokenizer.tokenizer.Tokenizer`.
- **Public Classes**: None.
- **Public Functions**: `main(args_list: Optional[List[str]]) -> int`
- **Entry Points**: Executes `sys.exit(main())` when invoked from shell.

#### `train_tokenizer.py`
- **File Path**: `train_tokenizer.py`
- **Purpose**: Trains a Byte-Pair Encoding (BPE) vocabulary from raw text files and saves artifacts to `models/tokenizer/`.
- **Dependencies**: `llm.tokenizer.tokenizer`, `llm.tokenizer.config`.
- **Imports**: `argparse`, `os`, `sys`, `llm.tokenizer.tokenizer.Tokenizer`, `llm.tokenizer.config.TokenizerConfig`.
- **Public Classes**: None.
- **Public Functions**: `main() -> int`
- **Entry Points**: Executes `sys.exit(main())` when invoked from shell.

#### `inspect_*.py` / `cli/inspect_*.py`
- **File Paths**: `inspect_attention.py`, `inspect_config.py`, `inspect_cross_entropy.py`, `inspect_dataloader.py`, `inspect_dataset.py`, `inspect_feedforward.py`, `inspect_gpt_model.py`, `inspect_layernorm.py`, `inspect_optimizer.py`, `inspect_positional_embedding.py`, `inspect_scheduler.py`, `inspect_token_embedding.py`, `inspect_trainer.py`, `inspect_transformer_block.py`.
- **Purpose**: Subsystem inspection scripts that execute dry-runs, print tensor shapes, verify gradient flows, and validate layer outputs.
- **Dependencies**: Corresponding `llm.<module>` components and `torch`.
- **Public Functions**: `main() -> int` in each module.
- **Entry Points**: Command-line diagnostic execution.

---

## 3. Subsystem Class Specifications

### `GPTModel` (`llm/gpt/model.py`)
- **Responsibility**: Top-level decoder-only Transformer container combining embeddings, blocks, LayerNorm, and LM head.
- **Constructor Parameters**:
  - `config: ModelConfig`: Central model configuration instance.
- **Internal State**:
  - `self.model_config`: Stored `ModelConfig`.
  - `self.embeddings`: `EmbeddingStack` instance.
  - `self.blocks`: `nn.ModuleList([GPTTransformerBlock(config) for _ in range(config.n_layer)])`.
  - `self.ln_f`: `GPTLayerNorm(config.n_embd, eps=config.layer_norm_epsilon)`.
  - `self.lm_head`: `LanguageModelHead(config.n_embd, config.vocab_size)`.
- **Public Methods**:
  - `forward(idx: torch.Tensor) -> torch.Tensor`: Accepts input token IDs `(B, L)` and returns logits `(B, L, V)`.
  - `get_num_params(non_embedding: bool = True) -> int`: Computes total or non-embedding parameter counts.
- **Interactions**: Calls `EmbeddingStack`, `GPTTransformerBlock`, `GPTLayerNorm`, `LanguageModelHead`, and `WeightTying`.

### `GPTTransformerBlock` (`llm/transformer/transformer_block.py`)
- **Responsibility**: Single Transformer layer with Pre-LayerNorm residual connections around Attention and FeedForward modules.
- **Constructor Parameters**:
  - `config: ModelConfig`: Model configuration.
- **Internal State**:
  - `self.ln_1`: `GPTLayerNorm(config.n_embd)`
  - `self.attn`: `MultiHeadAttention(config)`
  - `self.ln_2`: `GPTLayerNorm(config.n_embd)`
  - `self.mlp`: `FeedForward(config)`
  - `self.resid_dropout`: `nn.Dropout(config.resid_pdrop)`
- **Public Methods**:
  - `forward(x: torch.Tensor) -> torch.Tensor`: Computes $x + \text{Attn}(\text{LN}_1(x))$ followed by $x + \text{FFN}(\text{LN}_2(x))$.
- **Interactions**: Interacts directly with `GPTLayerNorm`, `MultiHeadAttention`, and `FeedForward`.

### `MultiHeadAttention` (`llm/attention/multi_head_attention.py`)
- **Responsibility**: Computes multi-head causal self-attention with scaled dot-product and causal masking.
- **Constructor Parameters**:
  - `config: ModelConfig`: Model configuration object.
- **Internal State**:
  - `self.c_attn`: `LinearProjection(n_embd -> 3 * n_embd)` (Combined Q, K, V projection).
  - `self.c_proj`: `LinearProjection(n_embd -> n_embd)` (Output projection).
  - `self.attn_dropout`: `nn.Dropout(attn_pdrop)`
  - `self.resid_dropout`: `nn.Dropout(resid_pdrop)`
  - `self.head_splitter`: `HeadSplitter(n_head, head_dim)`
  - `self.head_merger`: `HeadMerger(n_head, head_dim)`
  - `self.scaled_dot_product`: `ScaledDotProductAttention(head_dim)`
- **Public Methods**:
  - `forward(x: torch.Tensor) -> torch.Tensor`: Takes hidden state `(B, L, d_model)`, computes self-attention, returns `(B, L, d_model)`.
- **Interactions**: Uses `LinearProjection`, `HeadSplitter`, `HeadMerger`, and `ScaledDotProductAttention`.

### `FeedForward` (`llm/feedforward/feed_forward.py`)
- **Responsibility**: Position-wise Feed-Forward Network expanding hidden dimension to $4 \times d_{\text{model}}$ and projecting back to $d_{\text{model}}$.
- **Constructor Parameters**:
  - `config: ModelConfig`: Model configuration object.
- **Internal State**:
  - `self.c_fc`: `nn.Linear(n_embd, 4 * n_embd)`
  - `self.act`: `GeLUActivation()` or `GELU()`
  - `self.c_proj`: `nn.Linear(4 * n_embd, n_embd)`
  - `self.dropout`: `nn.Dropout(resid_pdrop)`
- **Public Methods**:
  - `forward(x: torch.Tensor) -> torch.Tensor`: Takes `(B, L, d_model)` and returns `(B, L, d_model)`.
- **Interactions**: Uses `GeLUActivation` and custom weight initializer scaling.

### `GPTLayerNorm` (`llm/normalization/layer_norm.py`)
- **Responsibility**: Standard Layer Normalization with learnable elementwise affine parameters ($\gamma, \beta$) and bias.
- **Constructor Parameters**:
  - `normalized_shape: int`: Hidden state feature dimension.
  - `eps: float`: Epsilon value for numerical stability (default: `1e-5`).
- **Internal State**:
  - `self.weight`: `nn.Parameter(torch.ones(normalized_shape))`
  - `self.bias`: `nn.Parameter(torch.zeros(normalized_shape))`
  - `self.eps`: float
- **Public Methods**:
  - `forward(x: torch.Tensor) -> torch.Tensor`: Normalizes $x$ along the last dimension: $\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta$.
- **Interactions**: Invoked before MultiHeadAttention and FeedForward in Pre-LayerNorm configuration.

### `TokenEmbedding` (`llm/embedding/token_embedding.py`)
- **Responsibility**: Maps integer token IDs to dense embedding vectors of dimension $d_{\text{model}}$.
- **Constructor Parameters**:
  - `vocab_size: int`: Size of vocabulary.
  - `n_embd: int`: Embedding dimension.
- **Internal State**:
  - `self.weight`: `nn.Embedding(vocab_size, n_embd)`
- **Public Methods**:
  - `forward(idx: torch.Tensor) -> torch.Tensor`: Maps `(B, L)` $\rightarrow$ `(B, L, d_model)`.

### `PositionalEmbedding` (`llm/positional_embedding/positional_embedding.py`)
- **Responsibility**: Maps absolute sequence position indices $(0 \dots L-1)$ to dense learned positional embedding vectors.
- **Constructor Parameters**:
  - `max_position_embeddings: int`: Context window length.
  - `n_embd: int`: Embedding dimension.
- **Internal State**:
  - `self.weight`: `nn.Embedding(max_position_embeddings, n_embd)`
- **Public Methods**:
  - `forward(pos: torch.Tensor) -> torch.Tensor`: Maps position indices `(1, L)` or `(B, L)` $\rightarrow$ `(B, L, d_model)`.

### `EmbeddingStack` (`llm/gpt/embedding_stack.py`)
- **Responsibility**: Combines `TokenEmbedding` and `PositionalEmbedding` via elementwise addition and applies embedding dropout.
- **Constructor Parameters**:
  - `config: ModelConfig`: Model configuration object.
- **Internal State**:
  - `self.tok_emb`: `TokenEmbedding(config.vocab_size, config.n_embd)`
  - `self.pos_emb`: `PositionalEmbedding(config.context_length, config.n_embd)`
  - `self.drop`: `nn.Dropout(config.embd_pdrop)`
- **Public Methods**:
  - `forward(idx: torch.Tensor) -> torch.Tensor`: Input `(B, L)` $\rightarrow$ Output `(B, L, d_model)`.

### `Trainer` (`llm/trainer/trainer.py`)
- **Responsibility**: Orchestrates training steps, evaluation steps, optimizer updates, learning rate scheduling, progress logging, and checkpoint saving.
- **Constructor Parameters**:
  - `config: TrainerConfig`: Training configuration object.
  - `model: GPTModel`: Target GPT model instance.
  - `datamodule: DataModule`: Input data module providing train and val DataLoaders.
- **Internal State**:
  - `self.optimizer`: `AdamW` optimizer instance.
  - `self.scheduler`: BaseLRScheduler instance.
  - `self.checkpoint_manager`: `CheckpointManager` instance.
  - `self.evaluator`: `Evaluator` instance.
  - `self.step`: Current global step counter.
  - `self.best_val_loss`: Lowest validation loss recorded.
- **Public Methods**:
  - `train() -> Dict[str, Any]`: Starts training loop and returns metrics summary.
  - `save_checkpoint(step: int, loss: float)`: Triggers checkpoint manager.

### `Tokenizer` (`llm/tokenizer/tokenizer.py`)
- **Responsibility**: Public facade providing end-to-end BPE tokenization, pre-tokenization, encoding, decoding, and vocabulary management.
- **Constructor Parameters**:
  - `config: TokenizerConfig`: Tokenizer configuration.
  - `vocab: Vocabulary`: Vocabulary mapping instance.
  - `merges: List[Tuple[bytes, bytes]]`: Ordered list of BPE byte merge pairs.
- **Internal State**:
  - `self.normalizer`: `TextNormalizer`
  - `self.pretokenizer`: `RegexPretokenizer`
  - `self.vocab`: `Vocabulary`
  - `self.merges`: `List[Tuple[bytes, bytes]]`
  - `self._encoder`: `Encoder`
  - `self._decoder`: `Decoder`
- **Public Methods**:
  - `train(corpus_path: str, verbose: bool = False) -> Dict[str, Any]`: Trains BPE merges on corpus file.
  - `encode(text: str, allowed_special: bool = True) -> List[int]`: Converts text string to integer token IDs.
  - `decode(ids: List[int], skip_special_tokens: bool = False) -> str`: Converts integer token IDs to UTF-8 text string.
  - `save(path: str) -> None`: Saves `vocab.json`, `merges.txt`, `tokenizer.json`, and `metadata.json` to disk.
  - `load(path: str) -> Tokenizer`: Static factory method loading tokenizer artifacts from disk.

---

## 4. Subsystem Function Specifications

### `generate_tokens` (`cli/generate.py`)
- **Signature**:
  ```python
  def generate_tokens(
      model: GPTModel,
      tokenizer: Tokenizer,
      prompt: str,
      max_new_tokens: int = 100,
      temperature: float = 0.7,
      top_k: int = 50,
      top_p: float = 0.9,
      repetition_penalty: float = 1.1,
      device: str = "cpu",
      stream: bool = True,
  ) -> str
  ```
- **Inputs**: Model instance, Tokenizer instance, string prompt, sampling parameters, target device.
- **Outputs**: Full decoded text continuation string.
- **Side Effects**: Prints streaming token deltas to `sys.stdout` if `stream=True`.
- **Exceptions**: `RuntimeError` if tensor dimensions exceed model context window.
- **Callers**: `main()` in `cli/generate.py`.
- **Callees**: `tokenizer.encode()`, `model.forward()`, `torch.topk()`, `F.softmax()`, `torch.multinomial()`, `tokenizer.decode()`.

### `configure_adamw_optimizer` (`llm/optimizer/adamw.py`)
- **Signature**:
  ```python
  def configure_adamw_optimizer(
      model: nn.Module,
      learning_rate: float = 6e-4,
      weight_decay: float = 0.1,
      betas: Tuple[float, float] = (0.9, 0.95),
      eps: float = 1e-8,
  ) -> torch.optim.AdamW
  ```
- **Inputs**: PyTorch model instance and hyperparameter floats.
- **Outputs**: Configured `torch.optim.AdamW` optimizer instance.
- **Side Effects**: Categorizes all trainable parameters into 2D weight decay parameters vs 1D bias/LayerNorm non-decay parameters.
- **Exceptions**: `ValueError` if parameters have empty gradient attributes.
- **Callers**: `Trainer.__init__()`.
- **Callees**: `model.named_parameters()`.

---

## 5. Model Architecture & Tensor Flow Specifications

### Tensor Flow Diagrams & Shapes

```text
Input Token IDs (Batch, Sequence_Length) [Shape: B, L]
       │
       ▼
┌────────────────────────────────────────────────────────┐
│ EmbeddingStack                                         │
│  ├─ TokenEmbedding: (B, L) ──> (B, L, d_model)         │
│  ├─ PositionalEmbedding: (1, L) ──> (1, L, d_model)    │
│  └─ Addition + Dropout ──> (B, L, d_model)            │
└─────────────────────────────────┬──────────────────────┘
                                  │
                                  ▼
┌────────────────────────────────────────────────────────┐
│ N × GPTTransformerBlock                                │
│  ┌──────────────────────────────────────────────────┐  │
│  │ GPTLayerNorm (ln_1) ──> (B, L, d_model)          │  │
│  │ MultiHeadAttention                               │  │
│  │  ├─ Linear QKV: (B, L, 3 * d_model)              │  │
│  │  ├─ Head Splitter: (B, n_head, L, head_dim)      │  │
│  │  ├─ Scaled Dot-Product: (B, n_head, L, L)        │  │
│  │  ├─ Causal Mask (Lower Triangular)               │  │
│  │  ├─ Head Merger: (B, L, d_model)                 │  │
│  │  └─ Linear Projection: (B, L, d_model)           │  │
│  │ Residual Add: x = x + Attn(LN_1(x))              │  │
│  ├──────────────────────────────────────────────────┤  │
│  │ GPTLayerNorm (ln_2) ──> (B, L, d_model)          │  │
│  │ FeedForward                                      │  │
│  │  ├─ Linear Up: (B, L, 4 * d_model)               │  │
│  │  ├─ GELU Activation                              │  │
│  │  └─ Linear Down: (B, L, d_model)                 │  │
│  │ Residual Add: x = x + FFN(LN_2(x))               │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────┬──────────────────────┘
                                  │
                                  ▼
┌────────────────────────────────────────────────────────┐
│ Final GPTLayerNorm (ln_f): (B, L, d_model)             │
└─────────────────────────────────┬──────────────────────┘
                                  │
                                  ▼
┌────────────────────────────────────────────────────────┐
│ LanguageModelHead (Weight-Tied to TokenEmbedding)      │
│  Linear Projection: (B, L, d_model) ──> (B, L, V)      │
└─────────────────────────────────┬──────────────────────┘
                                  │
                                  ▼
Output Logits Tensor [Shape: B, L, V]
```

### Configurable Model Parameters

| Parameter | Type | Default (`medium`) | Description |
|---|---|---|---|
| `vocab_size` | `int` | `50,257` | Size of vocabulary dictionary |
| `context_length` | `int` | `1024` | Maximum sequence length ($L_{\text{max}}$) |
| `n_layer` | `int` | `12` | Number of Transformer blocks ($N$) |
| `n_head` | `int` | `12` | Number of attention heads ($n_{\text{head}}$) |
| `n_embd` | `int` | `768` | Hidden state vector dimension ($d_{\text{model}}$) |
| `embd_pdrop` | `float` | `0.1` | Dropout rate for embedding stack |
| `attn_pdrop` | `float` | `0.1` | Dropout rate for attention weights |
| `resid_pdrop` | `float` | `0.1` | Dropout rate for residual connections |
| `layer_norm_epsilon` | `float` | `1e-5` | Numerical stability constant for LayerNorm |

---

## 6. End-to-End Training Pipeline

```text
Raw Corpus JSON/TXT Datasets
       │
       ▼
CorpusEncoder (train_tokenizer.py / encode_corpus.py)
       │ Uses Tokenizer (BPE Merge Pair Learning)
       ▼
Binary Token Dataset (.bin uint16/uint32 arrays)
       │
       ▼
BinaryCorpusDataset / TextDataset (llm/dataset/dataset.py)
       │ Chunked into contiguous context_length slices
       ▼
BatchCollator (llm/dataloader/collator.py)
       │ Shifted Inputs & Targets:
       │   Input  X: tokens[0 : L]
       │   Target Y: tokens[1 : L+1]
       ▼
PyTorch DataLoader + CUDA Prefetcher (llm/dataloader/prefetcher.py)
       │ Batches [B, L]
       ▼
GPTModel Forward Pass (llm/gpt/model.py)
       │ Logits [B, L, V]
       ▼
CausalCrossEntropyLoss (llm/loss/cross_entropy.py)
       │ Loss = CrossEntropy(Logits.view(B*L, V), Targets.view(B*L))
       ▼
Backward Pass (loss.backward())
       │ Compute Gradients
       ▼
Gradient Clipping (llm/optimizer/gradient_clipping.py)
       │ clip_grad_norm_(model.parameters(), max_norm=1.0)
       ▼
AdamW Optimizer Step (llm/optimizer/adamw.py)
       │ Update Weights (Decayed Weights vs Non-Decayed Biases)
       ▼
CosineLRScheduler Step (llm/scheduler/cosine_scheduler.py)
       │ Update Learning Rate (Linear Warmup -> Cosine Decay)
       ▼
CheckpointManager (llm/trainer/checkpoint_manager.py)
       └─ Saves best_checkpoint_medium.pt to disk
```

---

## 7. End-to-End Inference & Generation Pipeline (`generate.py`)

```text
User Text Prompt String (e.g. "function encrypt(")
       │
       ▼
Device Selection (CUDA -> MPS -> CPU)
       │
       ▼
Load Tokenizer Artifacts (vocab.json, merges.txt)
       │
       ▼
Load PyTorch Model Checkpoint (.pt)
       │
       ▼
Encode Prompt String -> Prompt Token IDs [1, L_prompt]
       │
       ▼
Generation Auto-Regressive Loop (for step in range(max_new_tokens)):
       │
       ├─ 1. Crop Context Window: idx_cond = input_ids[:, -context_length:]
       ├─ 2. Forward Pass: logits = model(idx_cond) -> [1, curr_L, V]
       ├─ 3. Select Last Logits: logits = logits[:, -1, :] -> [1, V]
       ├─ 4. Repetition Penalty: Scale logits of previously generated token IDs
       ├─ 5. Temperature Scaling: logits = logits / temperature
       ├─ 6. Top-K Filtering: Keep top-K highest probability logits, mask rest to -inf
       ├─ 7. Top-P (Nucleus) Filtering: Keep smallest set of logits with cumsum prob >= top_p
       ├─ 8. Softmax & Sampling: next_token = torch.multinomial(Softmax(logits))
       ├─ 9. Check EOS: If next_token == <|endoftext|>, break loop
       ├─ 10. Append Token: input_ids = cat(input_ids, next_token)
       └─ 11. Streaming Delta Decode:
               current_text = tokenizer.decode(generated_ids)
               delta_text = current_text[len(last_text):]
               print(delta_text, flush=True)
       │
       ▼
Final Decoded Output String Printed to Terminal
```

---

## 8. Byte-Pair Encoding (BPE) Tokenizer Subsystem

### Core Design
- **Algorithm**: Byte-Level BPE (GPT-2 standard representation).
- **Pre-tokenization Regex**: Splitting pattern based on GPT-2 pre-tokenization regex:
  ```python
  r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
  ```
- **Special Tokens**: `<|endoftext|>`, `<pad>`, `<bos>`, `<eos>`, `<unk>`.

### BPE Learning Loop (`llm/tokenizer/bpe.py`)
1. Pre-tokenize raw corpus text into byte sequences.
2. Count frequencies of adjacent byte pairs `(b1, b2)`.
3. Select most frequent byte pair and merge into new single token byte.
4. Record merged pair `(b1, b2)` in `merges.txt`.
5. Repeat until `vocab_size` target (e.g. `50,257`) is reached.

---

## 9. Configuration & Preset Engine

Presets are constructed via `get_preset(name, vocab_size, context_length)` in `llm/config/defaults.py`:

```python
PRESETS = {
    "tiny":   ModelConfig(n_layer=4,  n_head=4,  n_embd=128),
    "small":  ModelConfig(n_layer=8,  n_head=8,  n_embd=512),
    "medium": ModelConfig(n_layer=12, n_head=12, n_embd=768),  # GPT-2 Base (124M params)
    "base":   ModelConfig(n_layer=12, n_head=12, n_embd=768),
    "large":  ModelConfig(n_layer=24, n_head=16, n_embd=1024), # GPT-2 Medium (350M params)
}
```

---

## 10. Checkpoint Format & Persistence

Checkpoints are saved via `torch.save()` as `.pt` files by `CheckpointManager` (`llm/trainer/checkpoint_manager.py`).

### Saved Dictionary Structure
```python
{
    "step": int,                           # Global training step number
    "model_state_dict": dict,             # PyTorch model weights state dict
    "optimizer_state_dict": dict,         # AdamW momentum and variance buffers
    "scheduler_state_dict": dict,         # LR scheduler step state
    "best_loss": float,                   # Lowest recorded validation loss
    "model_config": ModelConfig,          # Full model architecture configuration
    "trainer_config": TrainerConfig,      # Full training loop configuration
    "timestamp": str,                     # ISO timestamp of checkpoint save
}
```

---

## 11. Project Flow Diagram

```text
┌────────────────────────────────────────────────────────┐
│ Raw Scraped JSON Datasets (GitHub, Docs, SO, Wiki)     │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ Tokenizer Subsystem (llm/tokenizer/bpe.py)             │
│  Train BPE merges ──> vocab.json, merges.txt           │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ Binary Corpus Encoder (encode_corpus.py)                │
│  Pretokenizes raw text ──> .bin uint16/uint32 arrays   │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ DataModule & DataLoader (llm/dataloader/)               │
│  Memory-mapped binary slices ──> BatchCollator [B, L]  │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ GPTModel Architecture (llm/gpt/model.py)              │
│  EmbeddingStack ──> N×TransformerBlock ──> LM Head      │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ CausalCrossEntropyLoss & Backward Pass (llm/loss/)    │
│  Shifted Targets ──> Loss ──> loss.backward()          │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ AdamW Optimizer & Cosine Scheduler (llm/optimizer/)   │
│  Decayed Weight Groups ──> Grad Clip ──> Step          │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ CheckpointManager (llm/trainer/checkpoint_manager.py) │
│  Saves checkpoints/v1_devto/best_checkpoint_medium.pt   │
└───────────────────────────┬────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│ Text Generation Interface (generate.py)               │
│  Loads .pt ──> Sampling Loop ──> Streaming Decoded Text│
└────────────────────────────────────────────────────────┘
```

---

## 12. File Dependency Import Graph

```text
generate.py
 └── cli/generate.py
      ├── llm/config/defaults.py
      │    └── llm/config/model_config.py
      ├── llm/gpt/model.py
      │    ├── llm/config/model_config.py
      │    ├── llm/normalization/layer_norm.py
      │    ├── llm/transformer/transformer_block.py
      │    │    ├── llm/attention/multi_head_attention.py
      │    │    │    ├── llm/attention/projections.py
      │    │    │    ├── llm/attention/head_splitter.py
      │    │    │    ├── llm/attention/head_merger.py
      │    │    │    ├── llm/attention/scaled_dot_product.py
      │    │    │    └── llm/attention/causal_mask.py
      │    │    ├── llm/feedforward/feed_forward.py
      │    │    │    └── llm/feedforward/activation.py
      │    │    └── llm/normalization/layer_norm.py
      │    ├── llm/gpt/embedding_stack.py
      │    │    ├── llm/embedding/token_embedding.py
      │    │    └── llm/positional_embedding/positional_embedding.py
      │    ├── llm/gpt/language_model_head.py
      │    └── llm/gpt/weight_tying.py
      └── llm/tokenizer/tokenizer.py
           ├── llm/tokenizer/bpe.py
           ├── llm/tokenizer/encoder.py
           ├── llm/tokenizer/decoder.py
           ├── llm/tokenizer/normalizer.py
           ├── llm/tokenizer/pretokenizer.py
           └── llm/tokenizer/serializer.py

train.py
 └── cli/train.py
      ├── llm/config/defaults.py
      ├── llm/gpt/model.py
      ├── llm/dataloader/datamodule.py
      │    ├── llm/dataloader/dataloader.py
      │    ├── llm/dataloader/collator.py
      │    └── llm/dataset/dataset.py
      └── llm/trainer/trainer.py
           ├── llm/loss/cross_entropy.py
           ├── llm/optimizer/adamw.py
           ├── llm/scheduler/cosine_scheduler.py
           └── llm/trainer/checkpoint_manager.py
```

---

## 13. Missing Components Audit Report

The following architectural features are **NOT currently implemented** in the Python codebase:

| Architectural Feature | Status in Codebase | Technical Notes |
|---|---|---|
| **KV Cache** | ❌ Not Implemented | Generation re-computes full context window key/value states on every step |
| **Flash Attention** | ❌ Not Implemented | Standard PyTorch scaled dot-product attention used |
| **RoPE (Rotary Positional Embeddings)** | ❌ Not Implemented | Learned absolute positional embeddings used (`PositionalEmbedding`) |
| **RMSNorm** | ❌ Not Implemented | Standard GPT-2 Layer Normalization with learnable bias used (`GPTLayerNorm`) |
| **Grouped Query Attention (GQA)** | ❌ Not Implemented | Standard Multi-Head Attention used ($N_q = N_k = N_v$) |
| **Speculative Decoding** | ❌ Not Implemented | Standard auto-regressive single-token sampling loop |
| **Mixed Precision (fp16 / bf16 / AMP)** | ❌ Not Implemented | Full single-precision float32 (`fp32`) computation used throughout |
| **Quantization (int8 / int4 / AWQ / GPTQ)** | ❌ Not Implemented | Model weights stored and executed as standard 32-bit floating point |
| **Standalone Evaluation Suite** | ❌ Not Implemented | Validation loss evaluator present; no external benchmark suite (lm-eval harness) |
| **Perplexity Evaluation Engine** | ❌ Not Implemented | Cross-entropy loss calculated; standalone perplexity reporting tool absent |
| **Distributed Training (DDP / FSDP / DeepSpeed)** | ❌ Not Implemented | Training loop executes on a single PyTorch device instance (`cuda`/`mps`/`cpu`) |
| **Gradient Checkpointing** | ❌ Not Implemented | All intermediate activations retained in memory during backward pass |

---

## 14. Architecture Codebase Statistics

| Metric | Count |
|---|---|
| **Total Python Files** | `234` |
| **Core Python Files (`llm/`, `cli/`, root)** | `193` |
| **Test Python Files (`tests/`)** | `41` |
| **Core Classes** | `164` |
| **Core Functions** | `371` |
| **CLI Entrypoint Wrappers** | `17` |
| **Neural Network Models & Submodules** | `9` (`GPTModel`, `GPTTransformerBlock`, `MultiHeadAttention`, `FeedForward`, `GPTLayerNorm`, `TokenEmbedding`, `PositionalEmbedding`, `EmbeddingStack`, `LanguageModelHead`) |
| **Dataset Classes** | `3` (`BinaryCorpusDataset`, `TextDataset`, `PretokenizedCorpus`) |
| **Configuration Schema Dataclasses** | `16` |
