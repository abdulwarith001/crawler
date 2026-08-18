import '../utils/polyfill.js';
import { DevDocsExtractor } from '../extractors/devdocs/devdocsExtractor.js';

async function main() {
  try {
    const extractor = new DevDocsExtractor();
    await extractor.extract();
  } catch (err: any) {
    console.error(`[DevDocs Extract CLI Error] ${err?.message || String(err)}`);
    process.exit(1);
  }
}

main();
