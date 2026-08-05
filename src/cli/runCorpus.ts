import { parseCliArgs } from './args.js';
import { CorpusBuilder } from '../corpus/corpusBuilder.js';

/**
 * CLI Corpus Runner for Language Model Training Pipeline
 *
 * Usage:
 * npm run corpus -- --input output/mdn-javascript.cleaned.json --output output/training_corpus.txt
 */
export async function runCorpus(): Promise<void> {
  const args = parseCliArgs();

  const rawInputPaths =
    args.inputs && args.inputs.length > 0
      ? args.inputs
      : args.input
      ? [args.input]
      : args.positional.length > 0
      ? [args.positional[0]]
      : [];

  const inputPaths = rawInputPaths
    .flatMap((p) => p.split(','))
    .map((p) => p.trim())
    .filter((p) => p.length > 0);


  const outputPath = args.output || 'output/training_corpus.txt';

  if (inputPaths.length === 0) {
    console.error('❌ Error: Missing input dataset path. Please specify --input output/dataset.cleaned.json');
    console.log('\nExample Usage:');
    console.log(
      '  npm run corpus -- --input output/mdn-javascript.cleaned.json --output output/training_corpus.txt\n'
    );
    process.exit(1);
  }

  const builder = new CorpusBuilder();

  try {
    await builder.buildCorpus(inputPaths, outputPath);
    console.log('✅ Corpus Builder pipeline finished successfully.');
  } catch (err: any) {
    console.error(`❌ Corpus Builder failed: ${err.message}`);
    process.exit(1);
  }
}

// Execute CLI runner if directly called
if (import.meta.url === `file://${process.argv[1]}`) {
  runCorpus();
}
