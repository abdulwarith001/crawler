import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs/promises';
import path from 'node:path';
import { DocExtractor } from '../../../src/extractors/documentation/docExtractor.js';
import { DocExtractorStorage } from '../../../src/extractors/documentation/storage/docExtractorStorage.js';
import { ExtractorConfigLoader } from '../../../src/extractors/documentation/config/extractorConfigLoader.js';

describe('DocExtractor Master Orchestrator', () => {
  const testInputDir = 'output/test_doc_extractor_input';
  const testOutputDir = 'output/test_doc_extractor_output';

  const configLoader = new ExtractorConfigLoader();
  const config = configLoader.load({
    inputDir: testInputDir,
    outputDir: testOutputDir,
  });

  const storage = new DocExtractorStorage(config);
  const extractor = new DocExtractor(storage);

  beforeEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  afterEach(async () => {
    await fs.rm(testInputDir, { recursive: true, force: true });
    await fs.rm(testOutputDir, { recursive: true, force: true });
  });

  it('should parse raw documentation HTML page and export structured extracted dataset', async () => {
    const rawPage = {
      url: 'https://nextjs.org/docs/getting-started',
      title: 'Getting Started',
      html: `
        <!DOCTYPE html>
        <html lang="en">
          <head><title>Getting Started | Next.js</title></head>
          <body>
            <article>
              <h1>Getting Started</h1>
              <p>Welcome to the Next.js documentation.</p>
              <pre><code class="language-bash">npm run dev</code></pre>
              <table>
                <tr><th>Option</th><th>Description</th></tr>
                <tr><td>--fresh</td><td>Clean build</td></tr>
              </table>
              <a href="/docs/routing">Routing Guide</a>
            </article>
          </body>
        </html>
      `,
    };

    await fs.mkdir(testInputDir, { recursive: true });
    await fs.writeFile(
      path.join(testInputDir, 'nextjs_getting_started.json'),
      JSON.stringify(rawPage, null, 2),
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
    expect(datasets[0].page.title).toBe('Getting Started | Next.js');
    expect(datasets[0].codeBlocks[0].language).toBe('bash');
    expect(datasets[0].codeBlocks[0].code).toBe('npm run dev');
    expect(datasets[0].tables[0].headers).toEqual(['Option', 'Description']);
    expect(datasets[0].links[0].text).toBe('Routing Guide');
    expect(datasets[0].metadata.totalCodeBlocks).toBe(1);
    expect(datasets[0].metadata.totalTables).toBe(1);
    expect(datasets[0].metadata.totalLinks).toBe(1);
  });
});
