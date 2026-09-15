import '../utils/polyfill.js';
import { BooksCollector } from '../plugins/books/booksCollector.js';

async function main() {
  const args = process.argv.slice(2);
  const configPath = args[0] || 'config/json/books.json';

  console.log(`[CLI] Launching Books Collection with config: "${configPath}"...`);
  const collector = await BooksCollector.fromConfigFile(configPath);
  await collector.run((msg) => console.log(msg));
}

main().catch((err) => {
  console.error('[CLI Error]', err);
  process.exit(1);
});
