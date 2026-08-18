import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { CorpusBuilder } from '../../src/corpus/corpusBuilder.js';

describe('CorpusBuilder Token Budgeting & Multi-Language Balancing Tests', () => {
  const testDir = path.resolve('output/test_corpus_budget');
  const inputPath = path.join(testDir, 'input.jsonl');
  const outputPath = path.join(testDir, 'corpus.jsonl');

  beforeEach(async () => {
    await fs.mkdir(testDir, { recursive: true });
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  it('correctly caps languages according to githubLanguageBudgets and sourceBudgets', async () => {
    // 1 char ~= 0.25 tokens (text of 400 chars ~= 100 tokens)
    const testRecords = [
      // 3 Python documents (100 tokens each = 300 tokens total)
      { id: '1', source: 'github', language: 'Python', text: 'A'.repeat(400) },
      { id: '2', source: 'github', language: 'Python', text: 'B'.repeat(400) },
      { id: '3', source: 'github', language: 'Python', text: 'C'.repeat(400) },

      // 4 C documents (100 tokens each = 400 tokens total)
      { id: '4', source: 'github', language: 'C', text: 'D'.repeat(400) },
      { id: '5', source: 'github', language: 'C', text: 'E'.repeat(400) },
      { id: '6', source: 'github', language: 'C', text: 'F'.repeat(400) },
      { id: '7', source: 'github', language: 'C', text: 'G'.repeat(400) },

      // 2 Wikipedia documents (100 tokens each = 200 tokens total)
      { id: '8', source: 'wikipedia', text: 'H'.repeat(400) },
      { id: '9', source: 'wikipedia', text: 'I'.repeat(400) },
    ];

    const lines = testRecords.map((r) => JSON.stringify(r)).join('\n');
    await fs.writeFile(inputPath, lines, 'utf-8');

    const builder = new CorpusBuilder({
      dedupInputPath: inputPath,
      outputCorpusPath: outputPath,
      sourceBudgets: {
        github: 300, // max 300 tokens of github
        wikipedia: 200,
      },
      githubLanguageBudgets: {
        Python: 200, // max 200 tokens of Python (accepts 2 docs)
        C: 100, // max 100 tokens of C (accepts only 1 doc!)
      },
      maxTotalTokens: 1000,
    });

    const result = await builder.buildCorpus(inputPath, outputPath);

    // Python allowed: 2 docs (200 tokens)
    // C allowed: 1 doc (100 tokens)
    // GitHub total: 300 tokens (3 docs)
    // Wikipedia allowed: 2 docs (200 tokens)
    // Total converted docs: 5 docs
    expect(result.totalDocumentsConverted).toBe(5);

    const breakdownRaw = await fs.readFile(path.join(testDir, 'source_breakdown.json'), 'utf-8');
    const breakdown = JSON.parse(breakdownRaw);

    expect(breakdown.sources.github.count).toBe(3);
    expect(breakdown.sources.github.estimatedTokens).toBe(300);
    expect(breakdown.sources.wikipedia.count).toBe(2);
    expect(breakdown.sources.wikipedia.estimatedTokens).toBe(200);
  });
});
