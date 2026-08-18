import '../utils/polyfill.js';
import { CpCollector } from '../plugins/cp/cpCollector.js';

async function main() {
  try {
    const collector = new CpCollector();
    await collector.collect();
  } catch (err: any) {
    console.error(`[CP Collect CLI Error] ${err?.message || String(err)}`);
    process.exit(1);
  }
}

main();
