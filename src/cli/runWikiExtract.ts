import '../utils/polyfill.js';
import { WikiExtractor } from '../extractors/wikipedia/wikiExtractor.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/raw/wikipedia';
  const outputDir = args[1] || 'output/extracted/wikipedia';

  const extractor = new WikiExtractor();
  await extractor.extract(
    {
      inputDir,
      outputDir,
      overwrite: true,
    },
    (msg) => console.log(msg)
  );
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
