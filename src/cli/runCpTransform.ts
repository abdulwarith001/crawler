import '../utils/polyfill.js';
import { CpTransformer } from '../transformers/cp/cpTransformer.js';

async function main() {
  try {
    const transformer = new CpTransformer();
    await transformer.transform();
  } catch (err: any) {
    console.error(`[CP Transform CLI Error] ${err?.message || String(err)}`);
    process.exit(1);
  }
}

main();
