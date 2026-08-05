import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { parseCliArgs } from './args.js';
import { ExtractionEngine } from '../engine/extractionEngine.js';
import { GeneratorPlugin, GeneratorSchema } from '../plugins/generatorPlugin.js';
import { BookPlugin, BookSchema } from '../plugins/bookPlugin.js';
import { ArticlePlugin, ArticleSchema } from '../plugins/articlePlugin.js';

/**
 * Resolves targeted extraction plugin and schema by name.
 */
function resolvePlugin(pluginName?: string) {
  const normalized = (pluginName || 'generator').toLowerCase().replace(/plugin$/, '');

  switch (normalized) {
    case 'article':
    case 'blog':
    case 'dev':
      return {
        name: 'ArticlePlugin',
        plugin: new ArticlePlugin(),
        schema: ArticleSchema,
        defaultOutput: 'output/articles.json',
      };

    case 'book':
    case 'books':
      return {
        name: 'BookPlugin',
        plugin: new BookPlugin(),
        schema: BookSchema,
        defaultOutput: 'output/books.json',
      };

    case 'generator':
    case 'generators':
    default:
      return {
        name: 'GeneratorPlugin',
        plugin: new GeneratorPlugin(),
        schema: GeneratorSchema,
        defaultOutput: 'output/generator.json',
      };
  }
}

/**
 * Stage 2 CLI Entry Point: Generic Extraction Engine
 * Command: npm run extract -- --plugin=article [inputFile] [outputFile]
 * Options: --plugin=generator | book | article
 */
async function main() {
  const cliArgs = parseCliArgs();

  // 1. Resolve Target Plugin & Schema
  const pluginConfig = resolvePlugin(cliArgs.plugin);

  // 2. Resolve Input File Path
  let inputFile = cliArgs.input || cliArgs.positional[0];

  if (!inputFile) {
    const outputDir = path.join(process.cwd(), 'output');
    let files: string[] = [];
    try {
      files = await fs.readdir(outputDir);
    } catch {
      console.error('❌ Output directory does not exist. Run "npm run crawl" first!');
      process.exit(1);
    }

    const crawlFiles = files.filter((f) => f.startsWith('crawl')).sort().reverse();
    if (crawlFiles.length === 0) {
      console.error('❌ No crawl output file found in output/ directory. Run "npm run crawl" first!');
      process.exit(1);
    }
    inputFile = path.join(outputDir, crawlFiles[0]);
  }

  // 3. Resolve Output File Path
  const outputFile = cliArgs.output || cliArgs.positional[1] || pluginConfig.defaultOutput;

  console.log(`\n⚙️ STAGE 2: RUNNING EXTRACTION ENGINE WITH ${pluginConfig.name.toUpperCase()}...`);
  console.log(`Plugin      : ${pluginConfig.name}`);
  console.log(`Input file  : ${inputFile}`);
  console.log(`Output file : ${outputFile}\n`);

  const engine = new ExtractionEngine();
  await engine.run({
    input: inputFile,
    output: outputFile,
    plugin: pluginConfig.plugin as any,
    schema: pluginConfig.schema as any,
  });
}

main().catch((err) => {
  console.error('❌ Extraction error:', err);
  process.exit(1);
});
