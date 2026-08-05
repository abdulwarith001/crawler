import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { SearchEvaluator, BenchmarkTestCase } from '../src/evaluation/searchEvaluator.js';
import { VectorItem } from '../src/types/search.js';

describe('SearchEvaluator', () => {
  const evalDir = path.join(process.cwd(), 'tests', 'eval_tmp');
  const evalFile = path.join(evalDir, 'articles.embeddings.json');

  let mockProvider: { embed: any };

  beforeEach(async () => {
    try {
      await fs.rm(evalDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }

    mockProvider = {
      embed: vi.fn().mockImplementation(async (query: string) => {
        if (query.toLowerCase().includes('proxy')) {
          return [1.0, 0.0];
        }
        return [0.0, 1.0];
      }),
    };
  });

  afterEach(async () => {
    try {
      await fs.rm(evalDir, { recursive: true, force: true });
    } catch {
      // Ignore
    }
  });

  it('should run benchmark test cases and calculate Top-1, Top-3, Top-5 accuracy', async () => {
    await fs.mkdir(evalDir, { recursive: true });

    const sampleVectors: VectorItem[] = [
      {
        id: 'proxy-constructor-1',
        text: 'The Proxy constructor creates Proxy objects.',
        embedding: [1.0, 0.0],
        metadata: { title: 'Proxy() constructor' },
      },
      {
        id: 'array-map-1',
        text: 'Array map method creates a new array.',
        embedding: [0.0, 1.0],
        metadata: { title: 'Array.prototype.map()' },
      },
    ];

    await fs.writeFile(evalFile, JSON.stringify(sampleVectors), 'utf-8');

    const testCases: BenchmarkTestCase[] = [
      { query: 'How do I create a Proxy?', expected: 'Proxy' },
      { query: 'What is Array.map()?', expected: 'map' },
    ];

    const evaluator = new SearchEvaluator();
    const report = await evaluator.evaluate(evalFile, testCases, mockProvider as any);

    expect(report.totalQueries).toBe(2);
    expect(report.top1Accuracy).toBe(100.0);
    expect(report.top3Accuracy).toBe(100.0);
    expect(report.top5Accuracy).toBe(100.0);
    expect(report.averageScore).toBeGreaterThan(0.5);
  });
});
