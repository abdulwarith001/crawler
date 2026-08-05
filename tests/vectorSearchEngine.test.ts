import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { VectorSearchEngine } from '../src/engine/vectorSearchEngine.js';
import { VectorItem } from '../src/types/search.js';

describe('VectorSearchEngine', () => {
  const testSearchDir = path.join(process.cwd(), 'tests', 'search_engine_tmp');
  const testDatasetFile = path.join(testSearchDir, 'articles.embeddings.json');

  let mockProvider: { embed: any };

  beforeEach(async () => {
    try {
      await fs.rm(testSearchDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }

    mockProvider = {
      embed: vi.fn().mockImplementation(async () => [1.0, 0.0, 0.0]),
    };
  });

  afterEach(async () => {
    try {
      await fs.rm(testSearchDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  it('should load vector dataset, calculate similarity scores, and return top K ranked search results', async () => {
    await fs.mkdir(testSearchDir, { recursive: true });

    const sampleVectors: VectorItem[] = [
      {
        id: 'use-effect-doc',
        text: 'React useEffect Hook synchronizes component with external systems.',
        embedding: [0.99, 0.01, 0.0], // High similarity to [1.0, 0.0, 0.0]
        metadata: { title: 'useEffect Hook', category: 'react' },
      },
      {
        id: 'use-state-doc',
        text: 'React useState Hook manages local state.',
        embedding: [0.70, 0.70, 0.0], // Medium similarity
        metadata: { title: 'useState Hook', category: 'react' },
      },
      {
        id: 'unrelated-doc',
        text: 'Python Django ORM database queries.',
        embedding: [0.0, 1.0, 0.0], // Orthogonal / zero similarity to query
        metadata: { title: 'Django ORM', category: 'python' },
      },
    ];

    await fs.writeFile(testDatasetFile, JSON.stringify(sampleVectors), 'utf-8');

    const searchEngine = new VectorSearchEngine();
    const { results, stats } = await searchEngine.search({
      dataset: testDatasetFile,
      query: 'How does useEffect work?',
      topK: 2,
      provider: mockProvider,
    });

    expect(stats.totalVectorsLoaded).toBe(3);
    expect(stats.topKReturned).toBe(2);
    expect(results.length).toBe(2);

    // Rank #1 should be useEffect doc (highest score ~0.75 under hybrid scoring)
    expect(results[0].id).toBe('use-effect-doc');
    expect(results[0].score).toBeGreaterThan(0.70);

    // Rank #2 should be useState doc (medium score ~0.49)
    expect(results[1].id).toBe('use-state-doc');
    expect(results[1].score).toBeGreaterThan(0.40);


  });

  it('should apply metadata filtering and skip non-matching vectors', async () => {
    await fs.mkdir(testSearchDir, { recursive: true });

    const sampleVectors: VectorItem[] = [
      {
        id: 'doc-1',
        text: 'React docs',
        embedding: [1.0, 0.0, 0.0],
        metadata: { category: 'react' },
      },
      {
        id: 'doc-2',
        text: 'Vue docs',
        embedding: [1.0, 0.0, 0.0],
        metadata: { category: 'vue' },
      },
    ];

    await fs.writeFile(testDatasetFile, JSON.stringify(sampleVectors), 'utf-8');

    const searchEngine = new VectorSearchEngine();
    const { results } = await searchEngine.search({
      dataset: testDatasetFile,
      query: 'frameworks',
      topK: 5,
      provider: mockProvider,
      filter: { category: 'react' },
    });

    expect(results.length).toBe(1);
    expect(results[0].id).toBe('doc-1');
  });

  it('should handle malformed vector records gracefully without halting search', async () => {
    await fs.mkdir(testSearchDir, { recursive: true });

    const sampleVectors: any[] = [
      { id: 'bad-doc', text: 'Bad', embedding: null, metadata: {} }, // Malformed
      { id: 'good-doc', text: 'Good', embedding: [1.0, 0.0, 0.0], metadata: {} },
    ];

    await fs.writeFile(testDatasetFile, JSON.stringify(sampleVectors), 'utf-8');

    const searchEngine = new VectorSearchEngine();
    const { results, stats } = await searchEngine.search({
      dataset: testDatasetFile,
      query: 'Test',
      topK: 5,
      provider: mockProvider,
    });

    expect(stats.totalVectorsLoaded).toBe(2);
    expect(stats.totalScored).toBe(1);
    expect(results.length).toBe(1);
    expect(results[0].id).toBe('good-doc');
  });
});
