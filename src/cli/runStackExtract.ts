import '../utils/polyfill.js';
import { StackExtractor } from '../extractors/stackoverflow/stackExtractor.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/raw/stackoverflow';
  const outputDir = args[1] || 'output/extracted/stackoverflow';

  const extractor = new StackExtractor();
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
