import '../utils/polyfill.js';
import { RedditExtractor } from '../extractors/reddit/redditExtractor.js';

async function main() {
  const args = process.argv.slice(2);
  const rawDir = args[0] || 'output/raw/reddit';
  const outputDir = args[1] || 'output/extracted/reddit';

  console.log(`[CLI] Launching Reddit Extraction...`);
  const extractor = new RedditExtractor({ rawDir, outputDir });
  await extractor.extractAll((msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
