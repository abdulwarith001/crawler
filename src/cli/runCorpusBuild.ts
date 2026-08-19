import '../utils/polyfill.js';
import fs from 'node:fs';
import { CorpusBuilder } from '../corpus/corpusBuilder.js';

async function main() {
  const args = process.argv.slice(2);
  const splitDir = args[0] || 'output/split';
  const finalDir = args[1] || 'output/final';

  const builder = new CorpusBuilder();

  if (fs.existsSync(splitDir) && fs.existsSync(`${splitDir}/train`)) {
    await builder.assembleFinalCorpus(splitDir, finalDir, (msg) => console.log(msg));
  } else {
    const inputDir = args[0] || 'output/deduplicated/deduplicated.jsonl';
    const outputPath = args[1] || 'output/corpus/corpus.jsonl';
    await builder.buildCorpus(inputDir, outputPath, (msg) => console.log(msg));
  }
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
