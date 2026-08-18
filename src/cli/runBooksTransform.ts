import '../utils/polyfill.js';
import { BookTransformer } from '../transformers/books/bookTransformer.js';

async function main() {
  const args = process.argv.slice(2);
  const extractedDir = args[0] || 'output/extracted/books';
  const transformedDir = args[1] || 'output/transformed/books';

  console.log(`[CLI] Launching Book Transformation to JSONL...`);
  const transformer = new BookTransformer(extractedDir, transformedDir);
  await transformer.transformAll((msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
