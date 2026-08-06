import { WikiTransformer } from '../transformers/wikipedia/wikiTransformer.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/extracted/wikipedia';
  const outputDir = args[1] || 'output/transformed/wikipedia';

  const transformer = new WikiTransformer();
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
