import '../utils/polyfill.js';
import { DevDocsTransformer } from '../transformers/devdocs/devdocsTransformer.js';

async function main() {
  try {
    const transformer = new DevDocsTransformer();
    await transformer.transform();
  } catch (err: any) {
    console.error(`[DevDocs Transform CLI Error] ${err?.message || String(err)}`);
    process.exit(1);
  }
}

main();
