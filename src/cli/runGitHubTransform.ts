import { GitHubTransformer } from '../transformers/github/githubTransformer.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/extracted/github';
  const outputDir = args[1] || 'output/transformed/github';

  const transformer = new GitHubTransformer();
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
