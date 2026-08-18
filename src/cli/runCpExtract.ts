import '../utils/polyfill.js';
import { CpExtractor } from '../extractors/cp/cpExtractor.js';

async function main() {
  try {
    const extractor = new CpExtractor();
    await extractor.extract();
  } catch (err: any) {
    console.error(`[CP Extract CLI Error] ${err?.message || String(err)}`);
    process.exit(1);
  }
}

main();
