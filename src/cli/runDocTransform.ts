import '../utils/polyfill.js';
import { DocTransformer } from '../transformers/documentation/docTransformer.js';

async function main() {
  const args = process.argv.slice(2);
  const overwrite = args.includes('--overwrite');
  const nonFlagArgs = args.filter((a) => !a.startsWith('--'));

  const inputDir = nonFlagArgs[0] || 'output/extracted/documentation';
  const outputDir = nonFlagArgs[1] || 'output/transformed/documentation';

  const transformer = new DocTransformer();
  await transformer.transform(
    {
      inputDir,
      outputDir,
      overwrite,
    },
    (msg) => console.log(msg)
  );
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
