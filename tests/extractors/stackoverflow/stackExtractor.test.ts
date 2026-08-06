import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { StackExtractor } from '../../../src/extractors/stackoverflow/stackExtractor.js';
import { StackExtractorStorage } from '../../../src/extractors/stackoverflow/storage/stackExtractorStorage.js';
import { ExtractorConfigLoader } from '../../../src/extractors/stackoverflow/config/extractorConfigLoader.js';

describe('StackExtractor Master Orchestrator', () => {
  const testInputDir = 'output/test_so_extractor_input';
  const testOutputDir = 'output/test_so_extractor_output';

  const configLoader = new ExtractorConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const storage = new StackExtractorStorage(config);
  const extractor = new StackExtractor(storage);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should parse raw Stack Overflow Q&A JSON dataset and export structured extracted records', async () => {
    const rawData = {
      items: [
        {
          question_id: 12345,
          title: 'How to split array in TypeScript?',
          body: '<p>Use <code>split</code></p><pre class="lang-ts"><code>const a = [1, 2];</code></pre>',
          score: 25,
          view_count: 500,
          tags: ['typescript', 'arrays'],
          creation_date: 1672531199,
          owner: {
            user_id: 10,
            display_name: 'alex',
            reputation: 1200,
          },
          answers: [
            {
              answer_id: 67890,
              body: '<pre class="lang-ts"><code>const chunk = (arr, size) => ...</code></pre>',
              score: 50,
              is_accepted: true,
              creation_date: 1672531200,
              owner: {
                user_id: 20,
                display_name: 'taylor',
              },
            },
          ],
        },
      ],
    };

    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'typescript.json'),
      JSON.stringify(rawData, null, 2),
      'utf-8'
    );

    const logs: string[] = [];
    const datasets = await extractor.extract(
      {
        inputDir: testInputDir,
        outputDir: testOutputDir,
      },
      (msg) => logs.push(msg)
    );

    expect(datasets.length).toBe(1);
    expect(datasets[0].question.id).toBe(12345);
    expect(datasets[0].question.detectedLanguage).toBe('TypeScript');
    expect(datasets[0].acceptedAnswer?.id).toBe(67890);
    expect(datasets[0].codeBlocks.length).toBeGreaterThan(0);
    expect(datasets[0].metadata.totalAnswers).toBe(1);
  });
});
