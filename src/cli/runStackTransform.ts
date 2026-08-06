import { StackTransformer } from '../transformers/stackoverflow/stackTransformer.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/extracted/stackoverflow';
  const outputDir = args[1] || 'output/transformed/stackoverflow';

  const transformer = new StackTransformer();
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
