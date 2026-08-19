#!/usr/bin/env node
import { SourceSelector } from '../selector/sourceSelector.js';

async function main(): Promise<void> {
  const customConfigPath = process.argv[2];
  const selector = new SourceSelector();

  try {
    const report = await selector.selectCorpus();
    console.log(`\n🎉 Source selection and token budgeting complete! Total Selected: ~${(report.totalSelectedTokens / 1_000_000).toFixed(2)}M tokens.`);
    process.exit(0);
  } catch (err: any) {
    console.error(`❌ Source selection failed: ${err.message}`);
    process.exit(1);
  }
}

main();
