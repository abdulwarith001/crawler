import '../utils/polyfill.js';
import { RedditTransformer } from '../transformers/reddit/redditTransformer.js';

async function main() {
  const args = process.argv.slice(2);
  const extractedDir = args[0] || 'output/extracted/reddit';
  const outputDir = args[1] || 'output/transformed/reddit';

  console.log(`[CLI] Launching Reddit Transformation...`);
  const transformer = new RedditTransformer({ extractedDir, outputDir });
  await transformer.transformAll((msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
