import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { SourceSelector } from '../../src/selector/sourceSelector.js';
import { SelectionConfigLoader } from '../../src/selector/config/selectionConfigLoader.js';

describe('SourceSelector Soft-Budget & Two-Tier Selection Tests', () => {
  const testDir = path.join(process.cwd(), 'tmp_test_selector');
  const inputDir = path.join(testDir, 'deduplicated');
  const outputDir = path.join(testDir, 'selected');
  const reportPath = path.join(outputDir, 'selection_report.json');

  beforeEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
    await fs.mkdir(inputDir, { recursive: true });
  });

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true });
  });

  it('should accept crossing document on soft budget overshoot for standard sources', async () => {
    // 3 documents of 400 tokens each (total 1200 tokens)
    const docs = [
      { id: 'so-1', source: 'stackoverflow', text: 'a'.repeat(1600), metadata: { estimatedTokens: 400 } },
      { id: 'so-2', source: 'stackoverflow', text: 'b'.repeat(1600), metadata: { estimatedTokens: 400 } },
      { id: 'so-3', source: 'stackoverflow', text: 'c'.repeat(1600), metadata: { estimatedTokens: 400 } },
    ];
    await fs.writeFile(
      path.join(inputDir, 'stackoverflow.jsonl'),
      docs.map((d) => JSON.stringify(d)).join('\n') + '\n',
      'utf-8'
    );

    // Budget is 500 tokens. doc 1 = 400 tokens. doc 2 = 400 tokens -> total 800 tokens (overshoot 300).
    const selector = new SourceSelector();
    const report = await selector.selectCorpus({
      inputDir,
      outputDir,
      reportOutputPath: reportPath,
      sourceBudgets: { stackoverflow: 500 },
    });

    expect(report.sources['stackoverflow'].configuredBudget).toBe(500);
    expect(report.sources['stackoverflow'].selectedDocuments).toBe(2);
    expect(report.sources['stackoverflow'].selectedTokens).toBe(800);
    expect(report.sources['stackoverflow'].overshootTokens).toBe(300);

    const outLines = (await fs.readFile(path.join(outputDir, 'stackoverflow.jsonl'), 'utf-8'))
      .trim()
      .split('\n');
    expect(outLines.length).toBe(2);
  });

  it('should select 100% of tokens for unlisted sources', async () => {
    const docs = [
      { id: 'bk-1', source: 'books', text: 'a'.repeat(400), metadata: { estimatedTokens: 100 } },
      { id: 'bk-2', source: 'books', text: 'b'.repeat(400), metadata: { estimatedTokens: 100 } },
      { id: 'bk-3', source: 'books', text: 'c'.repeat(400), metadata: { estimatedTokens: 100 } },
    ];
    await fs.writeFile(
      path.join(inputDir, 'books.jsonl'),
      docs.map((d) => JSON.stringify(d)).join('\n') + '\n',
      'utf-8'
    );

    const selector = new SourceSelector();
    const report = await selector.selectCorpus({
      inputDir,
      outputDir,
      reportOutputPath: reportPath,
      sourceBudgets: { stackoverflow: 500 }, // books is unlisted
    });

    expect(report.sources['books'].configuredBudget).toBeNull();
    expect(report.sources['books'].selectedDocuments).toBe(3);
    expect(report.sources['books'].selectedTokens).toBe(300);
    expect(report.sources['books'].overshootTokens).toBe(0);
  });

  it('should select whole multi-language repositories atomically and credit tokens per language', async () => {
    // Repo A (High Stars: 50,000): 2 TypeScript files (200 tokens) + 1 Markdown file (50 tokens) = 250 tokens
    // Repo B (Medium Stars: 10,000): 2 Python files (200 tokens) + 1 C++ file (100 tokens) = 300 tokens
    // Repo C (Low Stars: 10): 1 Python file (100 tokens)
    const docs = [
      { id: 'repoA-1', source: 'github', language: 'TypeScript', text: 'ts 1', metadata: { repository: 'facebook/repoA', stars: 50000, estimatedTokens: 100 } },
      { id: 'repoA-2', source: 'github', language: 'TypeScript', text: 'ts 2', metadata: { repository: 'facebook/repoA', stars: 50000, estimatedTokens: 100 } },
      { id: 'repoA-3', source: 'github', language: 'Markdown', text: 'md 1', metadata: { repository: 'facebook/repoA', stars: 50000, estimatedTokens: 50 } },

      { id: 'repoB-1', source: 'github', language: 'Python', text: 'py 1', metadata: { repository: 'pallets/repoB', stars: 10000, estimatedTokens: 100 } },
      { id: 'repoB-2', source: 'github', language: 'Python', text: 'py 2', metadata: { repository: 'pallets/repoB', stars: 10000, estimatedTokens: 100 } },
      { id: 'repoB-3', source: 'github', language: 'C++', text: 'cpp 1', metadata: { repository: 'pallets/repoB', stars: 10000, estimatedTokens: 100 } },

      { id: 'repoC-1', source: 'github', language: 'Python', text: 'py 3', metadata: { repository: 'user/repoC', stars: 10, estimatedTokens: 100 } },
    ];

    await fs.writeFile(
      path.join(inputDir, 'github.jsonl'),
      docs.map((d) => JSON.stringify(d)).join('\n') + '\n',
      'utf-8'
    );

    const selector = new SourceSelector();
    const report = await selector.selectCorpus({
      inputDir,
      outputDir,
      reportOutputPath: reportPath,
      sourceBudgets: { github: 500 },
      githubLanguageBudgets: {
        TypeScript: 150,
        Python: 150,
      },
    });

    const ghReport = report.sources['github'];
    expect(ghReport.configuredBudget).toBe(500);

    // Repo A (250 tokens) and Repo B (300 tokens) are selected completely (550 tokens total)
    // Repo C (low stars) is left unselected because 550 >= 500 budget
    expect(ghReport.selectedDocuments).toBe(6);
    expect(ghReport.selectedTokens).toBe(550);
    expect(ghReport.overshootTokens).toBe(50);

    // Multi-language accounting accurately credited per language:
    expect(ghReport.languages!['TypeScript'].selectedTokens).toBe(200);
    expect(ghReport.languages!['TypeScript'].selectedDocuments).toBe(2);

    expect(ghReport.languages!['Markdown'].selectedTokens).toBe(50);
    expect(ghReport.languages!['Markdown'].selectedDocuments).toBe(1);

    expect(ghReport.languages!['Python'].selectedTokens).toBe(200);
    expect(ghReport.languages!['Python'].selectedDocuments).toBe(2);

    expect(ghReport.languages!['C++'].selectedTokens).toBe(100);
    expect(ghReport.languages!['C++'].selectedDocuments).toBe(1);

    // Verify all 6 documents written into output/selected/github.jsonl
    const outLines = (await fs.readFile(path.join(outputDir, 'github.jsonl'), 'utf-8'))
      .trim()
      .split('\n');
    expect(outLines.length).toBe(6);
  });
});
