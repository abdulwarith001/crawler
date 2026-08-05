import { parseCliArgs } from './args.js';
import { EmbeddingEngine } from '../engine/embeddingEngine.js';
import { OllamaEmbeddingProvider } from '../providers/ollamaEmbeddingProvider.js';
import { ArticleAdapter } from '../adapters/articleAdapter.js';
import { BookAdapter } from '../adapters/bookAdapter.js';
import { GeneratorAdapter } from '../adapters/generatorAdapter.js';
import { ParagraphChunker } from '../chunking/paragraphChunker.js';
import { FixedSizeChunker } from '../chunking/fixedSizeChunker.js';
import { SentenceChunker } from '../chunking/sentenceChunker.js';
import { DocumentAdapter, Chunker } from '../types/embedding.js';

async function main() {
  const cliArgs = parseCliArgs();

  const inputPath = cliArgs.input || cliArgs.positional[0] || 'output/articles.cleaned.json';
  const outputPath = cliArgs.output || cliArgs.positional[1] || inputPath.replace('.cleaned.json', '.embeddings.json');
  const adapterName = (cliArgs.adapter || 'article').toLowerCase();
  const chunkerName = (cliArgs.chunker || 'paragraph').toLowerCase();
  const modelName = cliArgs.model || 'nomic-embed-text';
  const hostUrl = cliArgs.host || 'http://127.0.0.1:11434';

  // 1. Resolve DocumentAdapter Strategy
  let adapter: DocumentAdapter<any>;
  if (adapterName === 'article' || adapterName === 'articles') {
    adapter = new ArticleAdapter();
  } else if (adapterName === 'book' || adapterName === 'books') {
    adapter = new BookAdapter();
  } else if (adapterName === 'generator' || adapterName === 'generators') {
    adapter = new GeneratorAdapter();
  } else {
    console.error(`❌ Unknown adapter: "${adapterName}". Supported adapters: article, book, generator.`);
    process.exit(1);
  }

  // 2. Resolve Chunker Strategy
  let chunker: Chunker;
  if (chunkerName === 'paragraph' || chunkerName === 'para') {
    chunker = new ParagraphChunker();
  } else if (chunkerName === 'fixed' || chunkerName === 'fixedsize') {
    chunker = new FixedSizeChunker({ chunkSize: 500, overlap: 50 });
  } else if (chunkerName === 'sentence' || chunkerName === 'sent') {
    chunker = new SentenceChunker({ sentencesPerChunk: 3 });
  } else {
    console.error(`❌ Unknown chunker: "${chunkerName}". Supported chunkers: paragraph, fixed, sentence.`);
    process.exit(1);
  }

  // 3. Resolve Embedding Provider
  const provider = new OllamaEmbeddingProvider({
    model: modelName,
    host: hostUrl,
  });

  // 4. Instantiate and Run EmbeddingEngine Pipeline
  const engine = new EmbeddingEngine({
    input: inputPath,
    output: outputPath,
    provider,
    adapter,
    chunker,
  });

  try {
    await engine.run();
    console.log('🎉 STAGE 4 EMBEDDING PIPELINE COMPLETED SUCCESSFULLY!');
  } catch (err: any) {
    console.error(`❌ Pipeline failed: ${err.message}`);
    process.exit(1);
  }
}

main();
