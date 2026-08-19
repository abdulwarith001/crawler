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

  it('should implement Two-Tier GitHub language allocation with headroom fill', async () => {
    // GitHub with Python (configured 250 tokens), Rust (configured 100 tokens), and Zig (unlisted)
    // Overall GitHub budget is 500 tokens
    const docs = [
      { id: 'gh-py-1', source: 'github', language: 'Python', text: 'python code 1', metadata: { estimatedTokens: 150, language: 'Python' } },
      { id: 'gh-py-2', source: 'github', language: 'Python', text: 'python code 2', metadata: { estimatedTokens: 150, language: 'Python' } }, // crosses 250 -> 300
      { id: 'gh-py-3', source: 'github', language: 'Python', text: 'python code 3', metadata: { estimatedTokens: 150, language: 'Python' } }, // skipped
      { id: 'gh-rs-1', source: 'github', language: 'Rust', text: 'rust code 1', metadata: { estimatedTokens: 120, language: 'Rust' } }, // crosses 100 -> 120
      { id: 'gh-zig-1', source: 'github', language: 'Zig', text: 'zig code 1', metadata: { estimatedTokens: 100, language: 'Zig' } }, // unlisted -> fills headroom (300+120=420 < 500 -> 520)
      { id: 'gh-zig-2', source: 'github', language: 'Zig', text: 'zig code 2', metadata: { estimatedTokens: 100, language: 'Zig' } }, // skipped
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
        Python: 250,
        Rust: 100,
      },
    });

    const ghReport = report.sources['github'];
    expect(ghReport.configuredBudget).toBe(500);
    // Tier 1: Python selects 2 docs (300 tokens), Rust selects 1 doc (120 tokens) = 420 tokens
    // Tier 2: Zig (unlisted) adds 1 doc (100 tokens) -> 520 tokens >= 500 -> stops
    expect(ghReport.selectedDocuments).toBe(4);
    expect(ghReport.selectedTokens).toBe(520);
    expect(ghReport.overshootTokens).toBe(20);
  });

  it('should redistribute unmet language deficit starting from top configured languages', async () => {
    // Config: JavaScript (300), Python (200), TypeScript (200) -> Total 700 budget
    // TypeScript only has 1 doc of 80 tokens (deficit = 120 tokens)
    // JavaScript has 4 docs of 100 tokens (3 selected in Tier 1 = 300, 1 doc remaining = 100)
    // Python has 2 docs of 100 tokens (2 selected in Tier 1 = 200, 1 doc remaining = 100)
    const docs = [
      { id: 'gh-js-1', source: 'github', language: 'JavaScript', text: 'js 1', metadata: { estimatedTokens: 100, language: 'JavaScript' } },
      { id: 'gh-js-2', source: 'github', language: 'JavaScript', text: 'js 2', metadata: { estimatedTokens: 100, language: 'JavaScript' } },
      { id: 'gh-js-3', source: 'github', language: 'JavaScript', text: 'js 3', metadata: { estimatedTokens: 100, language: 'JavaScript' } },
      { id: 'gh-js-4', source: 'github', language: 'JavaScript', text: 'js 4', metadata: { estimatedTokens: 100, language: 'JavaScript' } }, // extra

      { id: 'gh-py-1', source: 'github', language: 'Python', text: 'py 1', metadata: { estimatedTokens: 100, language: 'Python' } },
      { id: 'gh-py-2', source: 'github', language: 'Python', text: 'py 2', metadata: { estimatedTokens: 100, language: 'Python' } },
      { id: 'gh-py-3', source: 'github', language: 'Python', text: 'py 3', metadata: { estimatedTokens: 100, language: 'Python' } }, // extra

      { id: 'gh-ts-1', source: 'github', language: 'TypeScript', text: 'ts 1', metadata: { estimatedTokens: 80, language: 'TypeScript' } }, // only 80 tokens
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
      sourceBudgets: { github: 700 },
      githubLanguageBudgets: {
        JavaScript: 300,
        Python: 200,
        TypeScript: 200,
      },
    });

    const ghReport = report.sources['github'];
    // In Tier 1: JS gets 3 docs (300), Python gets 2 docs (200), TS gets 1 doc (80) = 580 tokens. TS deficit = 120 tokens.
    // In Tier 1.5: Deficit (120) goes to JS first from top -> JS takes gh-js-4 (100 tokens). Remaining deficit = 20 tokens.
    // Next in top order is Python -> Python takes gh-py-3 (100 tokens, crossing remaining 20 deficit). Deficit exhausted!
    expect(ghReport.languages!['JavaScript'].selectedDocuments).toBe(4);
    expect(ghReport.languages!['JavaScript'].selectedTokens).toBe(400);

    expect(ghReport.languages!['Python'].selectedDocuments).toBe(3);
    expect(ghReport.languages!['Python'].selectedTokens).toBe(300);

    expect(ghReport.languages!['TypeScript'].selectedDocuments).toBe(1);
    expect(ghReport.languages!['TypeScript'].selectedTokens).toBe(80);

    // Total selected: 400 + 300 + 80 = 780 tokens (all 8 complete docs selected, none truncated)
    expect(ghReport.selectedDocuments).toBe(8);
    expect(ghReport.selectedTokens).toBe(780);
  });
});
