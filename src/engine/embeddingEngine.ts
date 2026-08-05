import {
  DocumentAdapter,
  Chunker,
  EmbeddingProvider,
  VectorDocument,
  EmbeddingStats,
  Document,
} from '../types/embedding.js';
import { EmbeddingCache } from '../cache/embeddingCache.js';
import { EmbeddingReader } from '../storage/embeddingReader.js';
import { EmbeddingWriter } from '../storage/embeddingWriter.js';

export interface EmbeddingEngineOptions<T = Record<string, unknown>> {
  input: string;
  output: string;
  provider: EmbeddingProvider;
  adapter: DocumentAdapter<T>;
  chunker: Chunker;
  cachePath?: string;
  reader?: EmbeddingReader;
  writer?: EmbeddingWriter;
  cache?: EmbeddingCache;
}

/**
 * EmbeddingEngine responsibility:
 * Orchestrates the conversion of cleaned JSON datasets into chunked vector embeddings using local Ollama models.
 */
export class EmbeddingEngine<T = Record<string, unknown>> {
  private inputPath: string;
  private outputPath: string;
  private provider: EmbeddingProvider;
  private adapter: DocumentAdapter<T>;
  private chunker: Chunker;
  private reader: EmbeddingReader;
  private writer: EmbeddingWriter;
  private cache: EmbeddingCache;

  constructor(options: EmbeddingEngineOptions<T>) {
    this.inputPath = options.input;
    this.outputPath = options.output;
    this.provider = options.provider;
    this.adapter = options.adapter;
    this.chunker = options.chunker;
    this.reader = options.reader ?? new EmbeddingReader();
    this.writer = options.writer ?? new EmbeddingWriter();
    this.cache = options.cache ?? new EmbeddingCache({ cachePath: options.cachePath });
  }

  async run(): Promise<EmbeddingStats> {
    console.log('\n==================================================');
    console.log('🚀 STARTING LOCAL EMBEDDING ENGINE');
    console.log(`Input Dataset : ${this.inputPath}`);
    console.log(`Output File   : ${this.outputPath}`);
    console.log(`Provider      : ${this.provider.name} (${this.provider.model})`);
    console.log(`Chunker       : ${this.chunker.name}`);
    console.log('==================================================\n');

    // 1. Load Embedding Cache from Disk
    await this.cache.load();

    // 2. Read Cleaned JSON Dataset
    console.log(`Reading ${this.inputPath}`);
    const records = await this.reader.read<T>(this.inputPath);
    console.log(`Loaded ${records.length} records`);

    // 3. Convert Records to Documents
    const documents: Document[] = [];
    for (const record of records) {
      try {
        const doc = this.adapter.toDocument(record);
        if (doc && doc.text) {
          documents.push(doc);
        }
      } catch (err: any) {
        console.warn(`⚠️ Error adapting record: ${err.message}`);
      }
    }
    console.log(`Converted records to ${documents.length} documents`);

    // 4. Chunk Documents
    const chunks: Document[] = [];
    for (const doc of documents) {
      try {
        const docChunks = this.chunker.chunk(doc);
        chunks.push(...docChunks);
      } catch (err: any) {
        console.warn(`⚠️ Error chunking document ${doc.id}: ${err.message}`);
      }
    }
    console.log(`Chunked into ${chunks.length} documents`);

    // 5. Generate Vector Embeddings (Cache Hit / Miss Workflow)
    let cacheHits = 0;
    let cacheMisses = 0;
    const vectorDocs: VectorDocument[] = [];

    console.log(`\nGenerating embeddings using ${this.provider.name} (${this.provider.model})...`);

    for (let i = 0; i < chunks.length; i++) {
      const chunk = chunks[i];
      const cachedVector = this.cache.get(chunk.text);
      const indexNum = i + 1;

      if (cachedVector) {
        cacheHits++;
        vectorDocs.push({
          id: chunk.id,
          text: chunk.text,
          embedding: cachedVector,
          metadata: chunk.metadata,
        });

        if (indexNum % 25 === 0 || indexNum === 1 || indexNum === chunks.length) {
          const percent = ((indexNum / chunks.length) * 100).toFixed(1);
          console.log(`[${indexNum}/${chunks.length}] (${percent}%) ⚡ CACHE HIT: ${chunk.id}`);
        }
      } else {
        cacheMisses++;
        try {
          const embedding = await this.provider.embed(chunk.text);
          this.cache.set(chunk.text, embedding);

          vectorDocs.push({
            id: chunk.id,
            text: chunk.text,
            embedding,
            metadata: chunk.metadata,
          });

          if (indexNum % 25 === 0 || indexNum === 1 || indexNum === chunks.length) {
            const percent = ((indexNum / chunks.length) * 100).toFixed(1);
            console.log(`[${indexNum}/${chunks.length}] (${percent}%) 🤖 GENERATED EMBEDDING (${embedding.length} dims): ${chunk.id}`);
          }
        } catch (err: any) {
          console.warn(`⚠️ [${indexNum}/${chunks.length}] Failed embedding for chunk ${chunk.id}: ${err.message}`);
        }
      }
    }

    console.log(`\n==================================================`);
    console.log(`Cache hits   : ${cacheHits}`);
    console.log(`Cache misses : ${cacheMisses}`);
    console.log(`==================================================\n`);


    // 6. Save Updated Cache to Disk
    await this.cache.save();

    // 7. Write Vector Output JSON File
    await this.writer.write(this.outputPath, vectorDocs);
    console.log(`Saved ${this.outputPath}`);

    console.log('\n==================================================');
    console.log('✅ EMBEDDING GENERATION COMPLETE');
    console.log(`Total Records Read      : ${records.length}`);
    console.log(`Total Chunks Processed  : ${chunks.length}`);
    console.log(`Cache Hits              : ${cacheHits}`);
    console.log(`Cache Misses            : ${cacheMisses}`);
    console.log(`Vector Output File      : ${this.outputPath}`);
    console.log('==================================================\n');

    return {
      totalRecordsRead: records.length,
      totalDocumentsCreated: documents.length,
      totalChunksCreated: chunks.length,
      cacheHits,
      cacheMisses,
      outputPath: this.outputPath,
    };
  }
}
