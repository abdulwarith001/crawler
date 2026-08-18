import '../utils/polyfill.js';
import { CorpusBuilder } from '../corpus/corpusBuilder.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/deduplicated/deduplicated.jsonl';
  const outputPath = args[1] || 'output/corpus/corpus.jsonl';

  const builder = new CorpusBuilder({
    dedupInputPath: inputDir,
    outputCorpusPath: outputPath,
  });

  await builder.buildCorpus(inputDir, outputPath, (msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
