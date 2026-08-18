import '../utils/polyfill.js';
import { DevDocsCollector } from '../plugins/devdocs/devdocsCollector.js';

async function main() {
  try {
    const collector = new DevDocsCollector();
    await collector.collect();
  } catch (err: any) {
    console.error(`[DevDocs Collect CLI Error] ${err?.message || String(err)}`);
    process.exit(1);
  }
}

main();
