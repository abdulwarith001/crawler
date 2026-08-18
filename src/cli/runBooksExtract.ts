import '../utils/polyfill.js';
import { BookExtractor } from '../extractors/books/bookExtractor.js';

async function main() {
  const args = process.argv.slice(2);
  const rawDir = args[0] || 'output/raw/books';
  const extractedDir = args[1] || 'output/extracted/books';

  console.log(`[CLI] Launching Generic Book Extraction...`);
  const extractor = new BookExtractor(rawDir, extractedDir);
  await extractor.extractAll((msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
