import * as fs from 'node:fs/promises';
import { parseCliArgs } from './args.js';
import { TransformationEngine } from '../engine/transformationEngine.js';
import { Transformer } from '../transformers/transformer.js';
import { BrandTransformer } from '../transformers/brandTransformer.js';
import { PowerTransformer } from '../transformers/powerTransformer.js';
import { PriceTransformer } from '../transformers/priceTransformer.js';
import { RatingTransformer } from '../transformers/ratingTransformer.js';
import { DateTransformer } from '../transformers/dateTransformer.js';
import { SlugTransformer } from '../transformers/slugTransformer.js';

import { FuelNormalizer } from '../transformers/fuelNormalizer.js';
import { ModelCleaner } from '../transformers/modelCleaner.js';
import { PowerCategoryTransformer } from '../transformers/powerCategoryTransformer.js';
import { AvailabilityTransformer } from '../transformers/availabilityTransformer.js';
import { UpcSanitizer } from '../transformers/upcSanitizer.js';
import { ReadingTimeTransformer } from '../transformers/readingTimeTransformer.js';
import { WordCountTransformer } from '../transformers/wordCountTransformer.js';
import { TagNormalizer } from '../transformers/tagNormalizer.js';
import { AuthorNormalizer } from '../transformers/authorNormalizer.js';
import { SummaryExcerptTransformer } from '../transformers/summaryExcerptTransformer.js';
import { DomainExtractor } from '../transformers/domainExtractor.js';
import { TimestampEnricher } from '../transformers/timestampEnricher.js';

/**
 * Resolves transformer plugins array from CLI argument or preset name.
 */
function resolveTransformers(transformerArg?: string): Transformer<any>[] {
  if (!transformerArg) {
    return [new BrandTransformer(), new PowerTransformer(), new SlugTransformer()];
  }

  const lower = transformerArg.toLowerCase().trim();

  // Presets
  if (lower === 'article' || lower === 'articles' || lower === 'blog') {
    return [
      new AuthorNormalizer(),
      new DateTransformer(),
      new WordCountTransformer(),
      new ReadingTimeTransformer(),
      new TagNormalizer(),
      new SummaryExcerptTransformer(),
      new SlugTransformer(),
      new DomainExtractor(),
      new TimestampEnricher(),
    ];
  }
  if (lower === 'book' || lower === 'books') {
    return [
      new PriceTransformer(),
      new RatingTransformer(),
      new AvailabilityTransformer(),
      new UpcSanitizer(),
      new SlugTransformer(),
      new DomainExtractor(),
      new TimestampEnricher(),
    ];
  }
  if (lower === 'generator' || lower === 'generators') {
    return [
      new BrandTransformer(),
      new ModelCleaner(),
      new FuelNormalizer(),
      new PowerTransformer(),
      new PowerCategoryTransformer(),
      new SlugTransformer(),
      new DomainExtractor(),
      new TimestampEnricher(),
    ];
  }

  // Comma-separated list
  const names = lower.split(',').map((s) => s.trim().replace(/transformer$/, ''));
  const list: Transformer<any>[] = [];

  for (const name of names) {
    switch (name) {
      case 'brand': list.push(new BrandTransformer()); break;
      case 'power': list.push(new PowerTransformer()); break;
      case 'price': list.push(new PriceTransformer()); break;
      case 'rating': list.push(new RatingTransformer()); break;
      case 'date': list.push(new DateTransformer()); break;
      case 'slug': list.push(new SlugTransformer()); break;
      case 'fuel': list.push(new FuelNormalizer()); break;
      case 'model': list.push(new ModelCleaner()); break;
      case 'powercategory': list.push(new PowerCategoryTransformer()); break;
      case 'availability': list.push(new AvailabilityTransformer()); break;
      case 'upc': list.push(new UpcSanitizer()); break;
      case 'readingtime': list.push(new ReadingTimeTransformer()); break;
      case 'wordcount': list.push(new WordCountTransformer()); break;
      case 'tags': list.push(new TagNormalizer()); break;
      case 'author': list.push(new AuthorNormalizer()); break;
      case 'excerpt': list.push(new SummaryExcerptTransformer()); break;
      case 'domain': list.push(new DomainExtractor()); break;
      case 'timestamp': list.push(new TimestampEnricher()); break;
      default:
        console.warn(`⚠️ Unknown transformer name "${name}"`);
    }
  }

  return list.length > 0 ? list : [new BrandTransformer(), new PowerTransformer(), new SlugTransformer()];
}

async function main() {
  const cliArgs = parseCliArgs();

  // 1. Resolve Input File Path
  const inputFile = cliArgs.input || cliArgs.positional[0] || 'output/generator.json';

  try {
    await fs.access(inputFile);
  } catch {
    console.error(`❌ Input dataset file "${inputFile}" does not exist. Run "npm run extract" first or specify a valid file!`);
    process.exit(1);
  }

  // 2. Resolve Output File Path
  let defaultOutput = 'output/generator.cleaned.json';
  if (inputFile.includes('.')) {
    const extIdx = inputFile.lastIndexOf('.');
    defaultOutput = inputFile.slice(0, extIdx) + '.cleaned.json';
  }
  const outputFile = cliArgs.output || cliArgs.positional[1] || defaultOutput;

  // 3. Resolve Transformers
  const transformerArg = cliArgs.transformers || cliArgs.plugin;
  const transformers = resolveTransformers(transformerArg);

  console.log('\n🧹 STAGE 3: RUNNING TRANSFORMATION ENGINE...');
  console.log(`Input file  : ${inputFile}`);
  console.log(`Output file : ${outputFile}`);
  console.log(`Pipeline    : ${transformers.map((t) => t.name).join(' -> ')}\n`);

  const engine = new TransformationEngine();
  await engine.run({
    input: inputFile,
    output: outputFile,
    transformers,
  });
}

main().catch((err) => {
  console.error('❌ Transformation error:', err);
  process.exit(1);
});
