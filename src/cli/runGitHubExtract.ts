import '../utils/polyfill.js';
import { GitHubExtractor } from '../extractors/github/githubExtractor.js';

async function main() {
  const args = process.argv.slice(2);
  const inputDir = args[0] || 'output/raw/github';
  const outputDir = args[1] || 'output/extracted/github';

  const extractor = new GitHubExtractor();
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
