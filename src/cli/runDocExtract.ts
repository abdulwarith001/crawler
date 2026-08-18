import '../utils/polyfill.js';
import { DocExtractor } from '../extractors/documentation/docExtractor.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/raw/documentation';
  const outputDir = args[1] || 'output/extracted/documentation';

  const extractor = new DocExtractor();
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
