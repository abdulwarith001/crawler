import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { WikiExtractor } from '../../../src/extractors/wikipedia/wikiExtractor.js';
import { WikiExtractorStorage } from '../../../src/extractors/wikipedia/storage/wikiExtractorStorage.js';
import { ExtractorConfigLoader } from '../../../src/extractors/wikipedia/config/extractorConfigLoader.js';

describe('WikiExtractor Master Orchestrator', () => {
  const testInputDir = 'output/test_wiki_extractor_input';
  const testOutputDir = 'output/test_wiki_extractor_output';

  const configLoader = new ExtractorConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const storage = new WikiExtractorStorage(config);
  const extractor = new WikiExtractor(storage);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should parse raw Wikipedia HTML article dataset and export structured extracted records', async () => {
    const rawData = {
      title: 'TypeScript',
      url: 'https://en.wikipedia.org/wiki/TypeScript',
      html: `
        <div id="mw-content-text">
          <table class="infobox">
            <caption class="infobox-title">TypeScript</caption>
            <tr><th>Developer</th><td>Microsoft</td></tr>
          </table>
          <p>TypeScript is a free and open-source high-level programming language developed by Microsoft.</p>
          <h2>History</h2>
          <p>TypeScript was first released in October 2012.</p>
          <div class="reflist"><ol><li id="cite_1">Reference 1</li></ol></div>
          <div id="mw-normal-catlinks"><ul><li><a href="/wiki/Category:TypeScript">TypeScript</a></li></ul></div>
        </div>
      `,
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
    expect(datasets[0].article.title).toBe('TypeScript');
    expect(datasets[0].summary.text).toContain('TypeScript is a free and open-source');
    expect(datasets[0].infobox?.data.Developer).toBe('Microsoft');
    expect(datasets[0].references.length).toBe(1);
    expect(datasets[0].categories).toEqual(['TypeScript']);
  });
});
