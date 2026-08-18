import '../utils/polyfill.js';
import { WikipediaDumpCollector } from '../plugins/wikipedia_dump/wikipediaDumpCollector.js';

async function main() {
  try {
    const collector = new WikipediaDumpCollector();
    await collector.collect();
  } catch (err: any) {
    console.error(`[Wikipedia Dump Collect CLI Error] ${err?.message || String(err)}`);
    process.exit(1);
  }
}

main();
