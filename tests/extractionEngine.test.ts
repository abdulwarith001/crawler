import { describe, it, expect, afterEach } from 'vitest';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { z } from 'zod';
import * as cheerio from 'cheerio';
import { ExtractionEngine } from '../src/engine/extractionEngine.js';
import { Plugin } from '../src/plugins/plugin.js';
import { JsonWriter } from '../src/storage/jsonWriter.js';
import { CrawledPage } from '../src/types/index.js';

const GeneratorSchema = z.object({
  brand: z.string(),
  model: z.string(),
  fuel: z.string(),
  power: z.string(),
});

type GeneratorRecord = z.infer<typeof GeneratorSchema>;

class TestGeneratorPlugin implements Plugin<GeneratorRecord> {
  readonly name = 'TestGeneratorPlugin';

  canExtract(page: CrawledPage): boolean {
    return page.url.includes('/generator/');
  }

  extract(page: CrawledPage, $: cheerio.CheerioAPI): GeneratorRecord | null {
    const brand = $('.brand').text().trim();
    const model = $('.model').text().trim();
    const fuel = $('.fuel').text().trim();
    const power = $('.power').text().trim();

    if (!brand || !model) return null;

    return { brand, model, fuel, power };
  }
}

describe('ExtractionEngine', () => {
  const tmpDir = path.join(process.cwd(), 'tests', 'engine_tmp');
  const inputFile = path.join(tmpDir, 'crawl.json');
  const outputFile = path.join(tmpDir, 'generators.json');

  afterEach(async () => {
    try {
      await fs.rm(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  });

  const mockPages: CrawledPage[] = [
    {
      url: 'https://example.com/generator/ECO5900E',
      parent: null,
      depth: 1,
      status: 200,
      title: 'ECO5900E Generator',
      html: '<html><body><span class="brand">FIRMAN</span><span class="model">ECO5900E</span><span class="fuel">Petrol</span><span class="power">3.5KW</span></body></html>',
      links: [],
      crawledAt: new Date().toISOString(),
    },
    {
      url: 'https://example.com/about',
      parent: null,
      depth: 1,
      status: 200,
      title: 'About Us',
      html: '<html><body><h1>About</h1></body></html>',
      links: [],
      crawledAt: new Date().toISOString(),
    },
  ];

  it('should process crawl dataset, execute plugin, validate schema, and write output JSON file', async () => {
    await JsonWriter.write(inputFile, mockPages);

    const engine = new ExtractionEngine<GeneratorRecord>();
    const plugin = new TestGeneratorPlugin();

    const stats = await engine.run({
      input: inputFile,
      output: outputFile,
      plugin,
      schema: GeneratorSchema,
    });

    expect(stats.totalPages).toBe(2);
    expect(stats.extractedCount).toBe(1);
    expect(stats.skippedPages).toBe(1);

    const outputContent = await fs.readFile(outputFile, 'utf-8');
    const parsedRecords = JSON.parse(outputContent);

    expect(parsedRecords).toEqual([
      {
        brand: 'FIRMAN',
        model: 'ECO5900E',
        fuel: 'Petrol',
        power: '3.5KW',
      },
    ]);
  });

  it('should stream extraction when using jsonl input and output files', async () => {
    const jsonlInput = path.join(tmpDir, 'crawl.jsonl');
    const jsonlOutput = path.join(tmpDir, 'generators.jsonl');

    const lines = mockPages.map((p) => JSON.stringify(p)).join('\n') + '\n';
    await fs.mkdir(tmpDir, { recursive: true });
    await fs.writeFile(jsonlInput, lines, 'utf-8');

    const engine = new ExtractionEngine<GeneratorRecord>();
    const plugin = new TestGeneratorPlugin();

    const stats = await engine.run({
      input: jsonlInput,
      output: jsonlOutput,
      plugin,
      schema: GeneratorSchema,
    });

    expect(stats.totalPages).toBe(2);
    expect(stats.extractedCount).toBe(1);

    const outContent = await fs.readFile(jsonlOutput, 'utf-8');
    const records = outContent.trim().split('\n').map((l) => JSON.parse(l));

    expect(records).toHaveLength(1);
    expect(records[0].brand).toBe('FIRMAN');
  });
});

