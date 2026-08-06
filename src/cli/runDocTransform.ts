import { DocTransformer } from '../transformers/documentation/docTransformer.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/extracted/documentation';
  const outputDir = args[1] || 'output/transformed/documentation';

  const transformer = new DocTransformer();
  await transformer.transform(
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
