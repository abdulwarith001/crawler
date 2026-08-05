import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { EmbeddingEngine } from '../src/engine/embeddingEngine.js';
import { ArticleAdapter } from '../src/adapters/articleAdapter.js';
import { ParagraphChunker } from '../src/chunking/paragraphChunker.js';
import { EmbeddingProvider } from '../src/types/embedding.js';

describe('EmbeddingEngine Pipeline', () => {
  const testEngineDir = path.join(process.cwd(), 'tests', 'embed_engine_tmp');
  const testInputFile = path.join(testEngineDir, 'articles.cleaned.json');
  const testOutputFile = path.join(testEngineDir, 'articles.embeddings.json');
  const testCacheFile = path.join(testEngineDir, '.embedding_cache.json');

  let mockProvider: EmbeddingProvider;

  beforeEach(async () => {
    try {
      await fs.rm(testEngineDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }

    mockProvider = {
      name: 'MockOllamaProvider',
      model: 'nomic-embed-text',
      embed: vi.fn().mockImplementation(async () => [0.1, 0.2, 0.3]),
    };
  });

  afterEach(async () => {
    try {
      await fs.rm(testEngineDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  it('should run full embedding pipeline, chunk documents, populate cache, and write vector output JSON file', async () => {
    await fs.mkdir(testEngineDir, { recursive: true });
    const sampleArticles = [
      {
        title: '',
        content: 'Hooks allow state in functional components.\n\nuseEffect synchronizes state with side effects.',
        slug: 'react-hooks',
        url: 'https://react.dev/hooks',
      },
      {
        title: '',
        content: 'TypeScript adds compile-time types.',
        slug: 'ts-apis',
        url: 'https://typescriptlang.org',
      },
    ];

    await fs.writeFile(testInputFile, JSON.stringify(sampleArticles), 'utf-8');

    const engine = new EmbeddingEngine({
      input: testInputFile,
      output: testOutputFile,
      provider: mockProvider,
      adapter: new ArticleAdapter(),
      chunker: new ParagraphChunker(),
      cachePath: testCacheFile,
    });

    const stats = await engine.run();

    expect(stats.totalRecordsRead).toBe(2);
    expect(stats.totalChunksCreated).toBe(3); // 2 paragraphs from doc 1 + 1 paragraph from doc 2
    expect(stats.cacheHits).toBe(0);
    expect(stats.cacheMisses).toBe(3);
    expect(mockProvider.embed).toHaveBeenCalledTimes(3);

    // Verify output file exists
    const fileContent = await fs.readFile(testOutputFile, 'utf-8');
    const parsedVectors = JSON.parse(fileContent);

    expect(parsedVectors.length).toBe(3);
    expect(parsedVectors[0].embedding).toEqual([0.1, 0.2, 0.3]);
    expect(parsedVectors[0].text).toBe('Hooks allow state in functional components.');
  });

  it('should reuse cached embeddings on subsequent runs and skip calling Ollama provider', async () => {
    await fs.mkdir(testEngineDir, { recursive: true });
    const sampleArticles = [
      {
        title: '',
        content: 'Cached paragraph text content.',
        slug: 'cached-article',
      },
    ];

    await fs.writeFile(testInputFile, JSON.stringify(sampleArticles), 'utf-8');

    const engine = new EmbeddingEngine({
      input: testInputFile,
      output: testOutputFile,
      provider: mockProvider,
      adapter: new ArticleAdapter(),
      chunker: new ParagraphChunker(),
      cachePath: testCacheFile,
    });

    // Run 1: Cache Miss
    await engine.run();
    expect(mockProvider.embed).toHaveBeenCalledTimes(1);

    // Reset mock calls
    vi.mocked(mockProvider.embed).mockClear();

    // Run 2: Cache Hit (should skip calling mockProvider.embed)
    const stats2 = await engine.run();
    expect(stats2.cacheHits).toBe(1);
    expect(stats2.cacheMisses).toBe(0);
    expect(mockProvider.embed).not.toHaveBeenCalled();
  });

  it('should be resilient when an individual chunk fails to embed and continue processing remaining chunks', async () => {
    await fs.mkdir(testEngineDir, { recursive: true });
    const sampleArticles = [
      { title: '', content: 'Failing text', slug: 'fail-doc' },
      { title: '', content: 'Successful text', slug: 'success-doc' },
    ];

    await fs.writeFile(testInputFile, JSON.stringify(sampleArticles), 'utf-8');

    vi.mocked(mockProvider.embed).mockImplementation(async (text: string) => {
      if (text.includes('Failing')) {
        throw new Error('Ollama out of VRAM error');
      }
      return [0.5, 0.5];
    });

    const engine = new EmbeddingEngine({
      input: testInputFile,
      output: testOutputFile,
      provider: mockProvider,
      adapter: new ArticleAdapter(),
      chunker: new ParagraphChunker(),
      cachePath: testCacheFile,
    });

    const stats = await engine.run();

    expect(stats.totalRecordsRead).toBe(2);
    expect(stats.totalChunksCreated).toBe(2);

    const fileContent = await fs.readFile(testOutputFile, 'utf-8');
    const parsedVectors = JSON.parse(fileContent);

    // Only the successful chunk is written
    expect(parsedVectors.length).toBe(1);
    expect(parsedVectors[0].text).toBe('Successful text');
  });

});
